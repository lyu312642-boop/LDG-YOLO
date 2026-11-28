"""Offline review-queue metrics for post-NMS RiderHead detections."""

import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics.models.yolo.detect import DetectionValidator

from .engine import eval_args, predict, write_json


class QueueValidator(DetectionValidator):
    def __init__(self, args, save_dir, category=2):
        super().__init__(args=args, save_dir=save_dir)
        self.category = category
        self.truth = {}
        self.candidates = defaultdict(list)

    def update_metrics(self, predictions, batch):
        for index, detection in enumerate(predictions):
            image = batch['im_file'][index]
            if image in self.truth:
                raise ValueError(f'Duplicate validation image {image}')
            labels = self._prepare_batch(index, batch)
            targets = labels['bbox'][labels['cls'] == self.category].cpu().numpy()
            self.truth[image] = (targets.reshape(-1, 4), labels['ori_shape'])
            if len(detection):
                original = self._prepare_pred(detection, labels)
                self.candidates[image] = original[original[:, 5] == self.category].cpu().numpy()
        super().update_metrics(predictions, batch)


def iou_one(box, targets):
    overlap = np.maximum(np.minimum(box[2:], targets[:, 2:]) - np.maximum(box[:2], targets[:, :2]), 0)
    intersection = overlap.prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (targets[:, 2:] - targets[:, :2]).prod(axis=1) - intersection
    return intersection / np.maximum(union, 1e-12)


def summarize(truth, candidates, resolution=960, budgets=(.25, .50, 1.00)):
    ranked = []
    total = tiny_total = 0
    for image, (targets, shape) in truth.items():
        tiny = (targets[:, 2:] - targets[:, :2]).min(axis=1) * resolution / max(shape) < 12
        total += len(targets)
        tiny_total += int(tiny.sum())
        available = np.ones(len(targets), dtype=bool)
        for row in sorted(candidates.get(image, []), key=lambda item: -item[4]):
            overlap = iou_one(row[:4], targets)
            matches = np.flatnonzero(available & (overlap >= .5))
            if matches.size:
                match = matches[overlap[matches].argmax()]
                available[match] = False
                ranked.append((float(row[4]), 1, int(tiny[match])))
            else:
                ranked.append((float(row[4]), 0, 0))
    if not truth or not total:
        raise ValueError('Fixed-FPPI evaluation requires labeled images and bare heads')
    ranked.sort(key=lambda item: -item[0])
    scores = np.array([row[0] for row in ranked])
    changes = np.flatnonzero(scores[:-1] != scores[1:]) + 1
    ends = np.r_[0, changes, len(ranked)]
    tp = np.r_[0, np.cumsum(np.array([row[1] for row in ranked], dtype=int))][ends]
    tiny_tp = np.r_[0, np.cumsum(np.array([row[2] for row in ranked], dtype=int))][ends]
    fp = ends - tp
    result = []
    for budget in budgets:
        index = np.searchsorted(fp, math.floor(budget * len(truth)), side='right') - 1
        count, positives, false = int(ends[index]), int(tp[index]), int(fp[index])
        result.append(dict(target_fppi=budget, observed_fppi=false / len(truth),
                           threshold=float(scores[count - 1]) if count else None, tp=positives, fp=false,
                           candidates_per_image=count / len(truth), crops_per_tp=count / positives if positives else None,
                           recall=positives / total, recall_lt12=float(tiny_tp[index]) / tiny_total if tiny_total else None))
    return {'images': len(truth), 'bare_heads': total, 'bare_heads_lt12': tiny_total, 'operating_points': result}


def evaluate_workload(model, data, output, split='val', device='0'):
    validator = QueueValidator(eval_args(data, split=split, device=device), Path(output))
    validator(model=model)
    return summarize(validator.truth, validator.candidates)


def export_review_queue(model, source, output, confidence, device='0', padding=.25):
    if len(model.names) != 3 or model.names.get(2, '').replace('-', ' ').lower() != 'no helmet':
        raise ValueError('The review queue expects RiderHead class 2 (no helmet)')
    if not 0 <= confidence <= 1 or padding < 0:
        raise ValueError('Select a confidence in [0, 1] and nonnegative crop padding')
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    pending = []
    for frame in predict(model, source, device=device, confidence=confidence):
        height, width = frame.orig_img.shape[:2]
        for detection in frame.boxes.data.cpu().tolist():
            x0, y0, x1, y1, score, cls = detection
            if int(cls) != 2:
                continue
            pad_x, pad_y = padding * (x1 - x0), padding * (y1 - y0)
            left, top = max(0, math.floor(x0 - pad_x)), max(0, math.floor(y0 - pad_y))
            right, bottom = min(width, math.ceil(x1 + pad_x)), min(height, math.ceil(y1 + pad_y))
            if left >= right or top >= bottom:
                continue
            filename = f'{len(pending) + 1:06d}.jpg'
            if not cv2.imwrite(str(destination / filename), frame.orig_img[top:bottom, left:right]):
                raise OSError(f'Could not write review crop {filename}')
            pending.append({'image': Path(frame.path).name, 'score': score, 'crop': filename,
                            'box_xyxy': [x0, y0, x1, y1], 'crop_xyxy': [left, top, right, bottom]})
    pending.sort(key=lambda item: -item['score'])
    for rank, entry in enumerate(pending, start=1):
        entry['rank'] = rank
    write_json(destination / 'review_queue.json', pending)
    return {'candidates': len(pending), 'output': str(destination)}
