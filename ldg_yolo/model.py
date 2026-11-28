"""Construct YOLO11s and the paper's P2 and LDG-YOLO architectures."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import RLock
from unittest.mock import patch

import torch
import ultralytics
import yaml
from ultralytics.nn import tasks

from .blocks import CDSF, CDSF_NODES, C3k2WithSDRE, DynamicUpsample, SDRE_KERNELS, UPSAMPLE_NODES


VARIANTS = ('ldg-yolo', 'yolo11s', 'ordinary-p2')
CONFIG = Path(__file__).parent / 'configs/ldg-yolo-s.yaml'
_PARSER_LOCK = RLock()


def model_config(variant):
    if variant == 'yolo11s':
        config = Path(ultralytics.__file__).parent / 'cfg/models/11/yolo11.yaml'
        architecture = yaml.safe_load(config.read_text(encoding='utf-8'))
        architecture['scale'] = 's'
        return architecture
    if variant not in VARIANTS:
        raise ValueError(f'Unknown model variant {variant!r}')
    architecture = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    if variant == 'ordinary-p2':
        for node in SDRE_KERNELS:
            architecture['backbone'][node][3].pop()
        for node in UPSAMPLE_NODES:
            architecture['head'][node - 11][2:] = ['nn.Upsample', [None, 2, 'nearest']]
        for node in CDSF_NODES:
            architecture['head'][node - 11][3] = [1]
    return architecture


@contextmanager
def ldg_parser():
    # Ultralytics 8.3.138 dispatches channel and repeat handling by the
    # identities of its C3k2 and Concat classes during YAML construction.
    with _PARSER_LOCK, patch.multiple(tasks, create=True, C3k2=C3k2WithSDRE,
                                     Concat=CDSF, DynamicUpsample=DynamicUpsample):
        yield


def build_model(architecture, nc=None, verbose=False):
    config = deepcopy(architecture)
    with ldg_parser():
        return tasks.DetectionModel(cfg=config, ch=3, nc=nc, verbose=verbose)


def copy_pretrained(model, source):
    pretrained = source.float().state_dict()
    target = model.state_dict()
    old_head = f'model.{len(source.model) - 1}.'
    new_head = f'model.{len(model.model) - 1}.'
    branch_shift = 1 if old_head != new_head else 0
    transfers = {}
    for key, value in pretrained.items():
        destination = key
        if key.startswith(old_head):
            parts = key[len(old_head):].split('.')
            if parts[0] in {'cv2', 'cv3'}:
                parts[1] = str(int(parts[1]) + branch_shift)
            destination = new_head + '.'.join(parts)
        if destination in target and target[destination].shape == value.shape:
            transfers[destination] = value
    model.load_state_dict({**target, **transfers}, strict=True)
    return len(transfers)


def load_state_checkpoint(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'ldg-yolo-state-v1':
        raise ValueError('Expected an LDG-YOLO portable state checkpoint')
    return payload


def model_from_checkpoint(path):
    payload = load_state_checkpoint(path)
    model = build_model(payload['architecture'])
    model.load_state_dict(payload['state_dict'], strict=True)
    model.names = payload['names']
    return model.eval()


def checkpoint_payload(model, epoch, metrics=None):
    return {
        'format': 'ldg-yolo-state-v1',
        'architecture': deepcopy(model.yaml),
        'names': dict(model.names),
        'epoch': int(epoch),
        'metrics': metrics or {},
        'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
