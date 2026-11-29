"""Paper training recipes, best960 selection, and inference entry points."""

import json
import math
import random
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data import build_yolo_dataset
from ultralytics.models.yolo.detect import DetectionPredictor, DetectionTrainer, DetectionValidator
from ultralytics.utils.torch_utils import de_parallel

from .model import build_model, checkpoint_payload, copy_pretrained, load_state_checkpoint, model_config
from .sva import SafeViewDataset


COMMON = dict(imgsz=960, epochs=300, nbs=64, workers=8, seed=43, deterministic=True, patience=0,
              amp=True, cache=False, rect=False, val=True, save=True, plots=False, pretrained=True,
              degrees=0., shear=0., perspective=0., flipud=0., fliplr=.5, mixup=0., copy_paste=0.,
              lr0=.001429, lrf=.01, weight_decay=.0005, warmup_epochs=3.)
RIDERHEAD = dict(batch=32, optimizer='AdamW', momentum=.9, warmup_bias_lr=0., translate=0., scale=.1,
                 hsv_h=0., hsv_s=0., hsv_v=0., cutmix=0., erasing=0., mosaic=.15, close_mosaic=10)
PUBLIC = dict(batch=8, optimizer='SGD', lr0=.01, momentum=.937, translate=.1, scale=.5,
              hsv_h=.015, hsv_s=.7, hsv_v=.4, mosaic=1., close_mosaic=10)


def eval_args(data, split='val', device='0', imgsz=960, max_det=300, workers=0):
    if split != 'val':
        raise ValueError('Evaluation requires the validation split (val)')
    return dict(data=str(data), split=split, device=device, imgsz=imgsz, max_det=max_det,
                batch=8, workers=workers, rect=False, half=False, conf=.001, iou=.7,
                plots=False, save_json=False, verbose=False)


def validation_metrics(validator):
    box = validator.metrics.box
    return {'precision': float(box.mp), 'recall': float(box.mr),
            'mAP50': float(box.map50), 'mAP50-95': float(box.map),
            'classes': {validator.names[int(index)]: {'AP50': float(box.all_ap[row, 0]),
                                                     'AP50-95': float(box.ap[row])}
                        for row, index in enumerate(box.ap_class_index)}}


def validate(model, output, **options):
    validator = DetectionValidator(args=eval_args(**options), save_dir=Path(output))
    validator(model=model)
    return validation_metrics(validator)


def predict(model, source, device='0', imgsz=960, confidence=.25, save=False, project=None, max_det=300):
    args = dict(device=device, imgsz=imgsz, conf=confidence, iou=.7, max_det=max_det,
                rect=False, half=False, verbose=False, save=save, project=project)
    predictor = DetectionPredictor(overrides=args)
    predictor.setup_model(model=model, verbose=False)
    return predictor(source=source, stream=True)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


class FP32LossValidator(DetectionValidator):
    def __call__(self, trainer=None, model=None):
        if trainer is None:
            return super().__call__(trainer=trainer, model=model)
        current = trainer.ema.ema if trainer.ema else trainer.model
        loss = current.loss

        def full_precision_loss(batch, predictions):
            raw = predictions[1] if isinstance(predictions, tuple) else predictions
            with torch.autocast(trainer.device.type, enabled=False):
                return loss(batch, [feature.float() for feature in raw])

        with patch.object(current, 'loss', side_effect=full_precision_loss):
            return super().__call__(trainer=trainer, model=model)


class PaperTrainer(DetectionTrainer):
    def __init__(self, overrides, variant, recipe, manifest=None, coco_weights=None, initial_state=None):
        self.variant = variant
        self.recipe = recipe
        self.manifest = json.loads(Path(manifest).read_text(encoding='utf-8')) if manifest else None
        self.coco_weights = coco_weights
        self.initial_state = initial_state
        self.best960 = -math.inf
        super().__init__(overrides=overrides)
        self.add_callback('on_model_save', self.save_selection)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.data.get('channels', 3) != 3:
            raise ValueError('The paper model expects three-channel inputs')
        model = build_model(model_config(self.variant), nc=self.data['nc'], verbose=verbose)
        if self.initial_state:
            model.load_state_dict(load_state_checkpoint(self.initial_state)['state_dict'], strict=True)
        else:
            copy_pretrained(model, YOLO(str(self.coco_weights)).model)
        return model

    def build_dataset(self, img_path, mode='train', batch=None):
        if mode == 'val' and self.recipe == 'riderhead':
            args = deepcopy(self.args)
            args.imgsz = 640
            stride = max(int(de_parallel(self.model).stride.max()), 32)
            return build_yolo_dataset(args, img_path, batch, self.data, mode=mode, rect=True, stride=stride)
        if mode == 'train' and self.manifest is not None:
            args = self.args
            stride = max(int(de_parallel(self.model).stride.max()), 32)
            return SafeViewDataset(img_path=img_path, imgsz=args.imgsz, batch_size=batch, augment=True,
                                   hyp=args, rect=False, cache=None, single_cls=False, stride=stride,
                                   pad=0., prefix='train: ', task='detect', classes=args.classes,
                                   data=self.data, fraction=args.fraction, manifest=self.manifest)
        return super().build_dataset(img_path, mode, batch)

    def get_validator(self):
        self.loss_names = 'box_loss', 'cls_loss', 'dfl_loss'
        if self.recipe == 'riderhead':
            args = deepcopy(self.args)
            args.imgsz = 640
            # Ultralytics stores the validation dataloader in self.test_loader.
            return FP32LossValidator(self.test_loader, args=args, save_dir=self.save_dir, _callbacks=self.callbacks)
        return DetectionValidator(args=eval_args(self.args.data, device=self.args.device, max_det=1000, workers=4),
                                  save_dir=self.save_dir / 'validation960')

    def evaluate_candidate(self, snapshot):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        benchmark, deterministic = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        try:
            with torch.random.fork_rng(devices=devices):
                return validate(snapshot.float(), self.save_dir / 'validation960', data=self.args.data,
                                device=self.args.device, max_det=300 if self.recipe == 'riderhead' else 1000,
                                workers=0 if self.recipe == 'riderhead' else 4)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = benchmark, deterministic

    def validate(self):
        if self.recipe == 'riderhead':
            return super().validate()
        metrics = self.evaluate_candidate(deepcopy(self.ema.ema).eval())
        self.public_selection_metrics = metrics
        fitness = metrics['mAP50-95']
        if self.best_fitness is None or fitness > self.best_fitness:
            self.best_fitness = fitness
        return {'metrics/precision(B)': metrics['precision'], 'metrics/recall(B)': metrics['recall'],
                'metrics/mAP50(B)': metrics['mAP50'], 'metrics/mAP50-95(B)': fitness}, fitness

    def save_selection(self, trainer):
        snapshot = deepcopy(self.ema.ema).eval().half()
        payload = checkpoint_payload(snapshot, self.epoch + 1)
        metrics = (self.evaluate_candidate(snapshot) if self.recipe == 'riderhead'
                   else self.public_selection_metrics)
        epoch = self.epoch + 1
        score = metrics['mAP50-95']
        if not math.isfinite(score):
            raise FloatingPointError(f'Nonfinite val960 mAP at epoch {epoch}')
        write_json(self.save_dir / 'selection960' / f'epoch_{epoch:03d}.json', {'epoch': epoch, **metrics})
        if score > self.best960:
            payload['metrics'] = metrics
            destination = self.wdir / 'best960.pt'
            pending = destination.with_suffix('.tmp')
            torch.save(payload, pending)
            pending.replace(destination)
            write_json(self.save_dir / 'best960_selection.json', {'epoch': epoch, **metrics})
            self.best960 = score

    def final_eval(self):
        # best960 is selected separately from the built-in checkpoint.
        return None


def train(data, variant, recipe, mode, manifest, coco_weights, initial_state, epochs, batch, workers, device, project, name):
    if recipe == 'public' and (mode != 'off' or manifest):
        raise ValueError('The public-data recipe uses --sva off')
    if mode == 'on' and not manifest:
        raise ValueError('Supply --sva-manifest generated from your RiderHead training split')
    if not (initial_state or coco_weights):
        raise ValueError('Supply --initial-state or the YOLO11s COCO --pretrained checkpoint')
    settings = {**COMMON, **(RIDERHEAD if recipe == 'riderhead' else PUBLIC)}
    if recipe == 'riderhead' and mode == 'off':
        settings['mosaic'] = 0.
    settings.update({k: v for k, v in dict(epochs=epochs, batch=batch, workers=workers).items() if v is not None})
    overrides = {**settings, 'model': 'yolo11s.yaml', 'data': str(data), 'device': device,
                 'project': str(project), 'name': name, 'max_det': 1000 if recipe == 'public' else 300}
    trainer = PaperTrainer(overrides, variant, recipe, manifest=manifest if mode == 'on' else None,
                           coco_weights=coco_weights, initial_state=initial_state)
    trainer.train()
    return trainer.save_dir
