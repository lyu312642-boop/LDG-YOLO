"""Prepare and sample the training-only safe-view augmentation plan."""

import json
import math
import random
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics.data.dataset import YOLODataset


ZOOMS = (1.6, 2.0)
VIEW_PROBABILITY = .3


def boxes(path, width, height):
    annotations = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            cls, cx, cy, bw, bh = map(float, line.split())
            annotations.append((int(cls), (cx - bw / 2) * width, (cy - bh / 2) * height,
                                (cx + bw / 2) * width, (cy + bh / 2) * height))
    return annotations


def crop_rect(width, height, target, zoom):
    crop_width, crop_height = round(width / zoom), round(height / zoom)
    center_x = (target[1] + target[3]) / 2
    center_y = (target[2] + target[4]) / 2
    left = max(0, min(round(center_x - crop_width / 2), width - crop_width))
    top = max(0, min(round(center_y - crop_height / 2), height - crop_height))
    return left, top, left + crop_width, top + crop_height


def classify(rect, box):
    left, top, right, bottom = rect
    _, x0, y0, x1, y1 = box
    eps = 1e-7
    if x0 >= left - eps and y0 >= top - eps and x1 <= right + eps and y1 <= bottom + eps:
        return 'inside'
    if min(right, x1) <= max(left, x0) + eps or min(bottom, y1) <= max(top, y0) + eps:
        return 'outside'
    return 'partial'


def choose(annotations, width, height, zoom):
    scale = min(640 / width, 640 / height)
    tiny = [i for i, (cls, x0, y0, x1, y1) in enumerate(annotations)
            if cls == 2 and min(x1 - x0, y1 - y0) * scale < 8]
    candidates = []
    for index in tiny:
        rect = crop_rect(width, height, annotations[index], zoom)
        statuses = [classify(rect, box) for box in annotations]
        if 'partial' in statuses or statuses[index] != 'inside':
            continue
        inside = [i for i, status in enumerate(statuses) if status == 'inside']
        candidates.append((len(set(inside).intersection(tiny)),
                           sum(annotations[i][0] == 0 for i in inside), len(inside), -index, rect, inside))
    if candidates:
        *_, rect, inside = max(candidates)
        return rect, inside
    return None


def normalized_crop(annotations, rect, inside):
    left, top, right, bottom = rect
    width, height = right - left, bottom - top
    labels, targets = [], []
    for index in inside:
        cls, x0, y0, x1, y1 = annotations[index]
        x0, x1 = max(1e-7, (x0 - left) / width), min(1 - 1e-7, (x1 - left) / width)
        y0, y1 = max(1e-7, (y0 - top) / height), min(1 - 1e-7, (y1 - top) / height)
        labels.append(cls)
        targets.append([float(f'{value:.12f}') for value in ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)])
    return labels, targets


def prepare_manifest(images, labels, output):
    paths = sorted(path for path in Path(images).iterdir() if path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not paths:
        raise ValueError('No training images found')
    counts = {'eligible': 0, 'zoom_1.6': 0, 'zoom_2.0': 0}
    plans = {}
    for image in paths:
        with Image.open(image) as opened:
            width, height = opened.size
        annotations = boxes(Path(labels) / f'{image.stem}.txt', width, height)
        variants = []
        for zoom in ZOOMS:
            chosen = choose(annotations, width, height, zoom)
            if chosen is not None:
                rect, inside = chosen
                classes, targets = normalized_crop(annotations, rect, inside)
                variants.append({'zoom': zoom, 'rect': rect, 'cls': classes, 'bboxes': targets})
                counts[f'zoom_{zoom}'] += 1
        if variants:
            plans[image.name] = variants
            counts['eligible'] += 1
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'parent_images': len(paths), 'probability_per_eligible_view': VIEW_PROBABILITY,
                                  'counts': counts, 'plans': plans}, ensure_ascii=False, indent=2), encoding='utf-8')
    return counts


class SafeViewDataset(YOLODataset):
    def __init__(self, *args, manifest, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.augment or self.rect or len(self) != manifest['parent_images']:
            raise ValueError('SVA requires a manifest for the matching non-rectangular training split')
        if not set(manifest['plans']).issubset({Path(path).name for path in self.im_files}):
            raise ValueError('SVA manifest contains images outside the training split')
        self.crop_plans = manifest['plans']
        self.view_probability = manifest['probability_per_eligible_view']

    def get_image_and_label(self, index):
        path = self.im_files[index]
        variants = self.crop_plans.get(Path(path).name)
        if not variants or random.random() >= self.view_probability:
            return super().get_image_and_label(index)
        selected = random.choice(variants)
        left, top, right, bottom = selected['rect']
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = image[top:bottom, left:right]
        h0, w0 = image.shape[:2]
        if (w0, h0) != (right - left, bottom - top):
            raise ValueError(f'SVA plan does not match image geometry: {path}')
        ratio = self.imgsz / max(h0, w0)
        if ratio != 1:
            width = min(math.ceil(w0 * ratio), self.imgsz)
            height = min(math.ceil(h0 * ratio), self.imgsz)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        label = deepcopy(self.labels[index])
        label.pop('shape', None)
        label.update(img=image, ori_shape=(h0, w0), resized_shape=image.shape[:2],
                     ratio_pad=(image.shape[0] / h0, image.shape[1] / w0), segments=[],
                     cls=np.asarray(selected['cls'], dtype=np.float32).reshape(-1, 1),
                     bboxes=np.asarray(selected['bboxes'], dtype=np.float32).reshape(-1, 4))
        return self.update_labels_info(label)
