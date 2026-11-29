"""Run the LDG-YOLO experiments from a clean checkout."""

import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics.utils.torch_utils import get_flops

from .engine import predict, train, validate, write_json
from .model import VARIANTS, build_model, model_config, model_from_checkpoint
from .sva import prepare_manifest
from .workload import evaluate_workload, export_review_queue


def _emit(result, output=None):
    if output:
        write_json(output, result)
    print(json.dumps(result, indent=2))


def _checkpoint_command(commands, name, description):
    command = commands.add_parser(name, help=description)
    command.add_argument('--weights', type=Path, required=True)
    command.add_argument('--device', default='0', help='CUDA index or cpu')
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ldg-yolo', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    inspect = commands.add_parser('inspect', help='Show architecture parameter count and detection strides')
    inspect.add_argument('--model', choices=VARIANTS, default='ldg-yolo')
    inspect.add_argument('--classes', type=int, default=3)
    sva = commands.add_parser('prepare-sva', help='Generate a safe-view manifest from RiderHead training labels')
    sva.add_argument('--images', type=Path, required=True)
    sva.add_argument('--labels', type=Path, required=True)
    sva.add_argument('--output', type=Path, required=True)

    training = commands.add_parser('train', help='Train and select the best val960 checkpoint')
    training.add_argument('--data', type=Path, required=True)
    training.add_argument('--model', choices=VARIANTS, default='ldg-yolo')
    training.add_argument('--recipe', choices=('riderhead', 'public'), default='riderhead')
    training.add_argument('--sva', choices=('on', 'off'))
    training.add_argument('--sva-manifest', type=Path)
    init = training.add_mutually_exclusive_group(required=True)
    init.add_argument('--pretrained', type=Path, help='Official YOLO11s COCO weights')
    init.add_argument('--initial-state', type=Path, help='Portable paper initialization checkpoint')
    training.add_argument('--epochs', type=int)
    training.add_argument('--batch', type=int)
    training.add_argument('--workers', type=int)
    training.add_argument('--device', default='0')
    training.add_argument('--project', type=Path, default=Path('runs'))
    training.add_argument('--name', default='train')

    evaluation = _checkpoint_command(commands, 'val', 'Evaluate AP on the validation split')
    workload = _checkpoint_command(commands, 'workload', 'Evaluate the validation review queue at fixed FPPI')
    for command in (evaluation, workload):
        command.add_argument('--data', type=Path, required=True)
        command.add_argument('--split', choices=('val',), default='val')
        command.add_argument('--output', type=Path)
    evaluation.add_argument('--max-det', type=int, default=300)

    inference = _checkpoint_command(commands, 'predict', 'Predict and save detections on images')
    inference.add_argument('--source', required=True)
    inference.add_argument('--project', type=Path, default=Path('runs/predict'))
    inference.add_argument('--conf', type=float, default=.25)

    queue = _checkpoint_command(commands, 'queue', 'Export ranked, context-padded RiderHead review crops')
    queue.add_argument('--source', required=True)
    queue.add_argument('--output', type=Path, required=True)
    queue.add_argument('--conf', type=float, required=True, help='Confidence calibrated on the validation images')
    queue.add_argument('--padding', type=float, default=.25, help='Crop context per side as a fraction of box size')

    benchmark = _checkpoint_command(commands, 'benchmark', 'Measure CUDA FP16 forward latency')
    benchmark.add_argument('--warmup', type=int, default=50)
    benchmark.add_argument('--iterations', type=int, default=200)
    args = parser.parse_args(argv)

    if args.command == 'inspect':
        torch.set_num_threads(2)
        model = build_model(model_config(args.model), nc=args.classes)
        _emit({'model': args.model, 'parameters': sum(p.numel() for p in model.parameters()),
               'detection_strides': [int(value) for value in model.stride.tolist()]})
        return
    if args.command == 'prepare-sva':
        _emit(prepare_manifest(args.images, args.labels, args.output))
        return
    if args.command == 'train':
        mode = args.sva or ('on' if args.recipe == 'riderhead' else 'off')
        directory = train(args.data, args.model, args.recipe, mode, args.sva_manifest, args.pretrained,
                          args.initial_state, args.epochs, args.batch, args.workers, args.device, args.project, args.name)
        print(directory / 'weights/best960.pt')
        return

    model = model_from_checkpoint(args.weights)
    if args.command == 'val':
        _emit(validate(model, 'runs/val', data=args.data, split=args.split, device=args.device,
                       max_det=args.max_det), args.output)
    elif args.command == 'workload':
        _emit(evaluate_workload(model, args.data, 'runs/workload', split=args.split, device=args.device), args.output)
    elif args.command == 'predict':
        for result in predict(model, args.source, device=args.device, confidence=args.conf, save=True, project=str(args.project)):
            print(f'{result.path}: {len(result.boxes)} detections')
    elif args.command == 'queue':
        _emit(export_review_queue(model, args.source, args.output, args.conf, device=args.device, padding=args.padding))
    else:
        if not torch.cuda.is_available() or args.device == 'cpu' or args.iterations < 1 or args.warmup < 0:
            parser.error('benchmark requires CUDA, at least one timed iteration, and nonnegative warm-up')
        device = torch.device(f'cuda:{args.device}')
        parameters = sum(parameter.numel() for parameter in model.parameters())
        with torch.inference_mode():
            model = model.fuse(verbose=False)
            gflops = float(get_flops(model, imgsz=960))
            model = model.to(device).half()
            generator = torch.Generator(device=device).manual_seed(43)
            image = torch.rand((1, 3, 960, 960), generator=generator, device=device, dtype=torch.float16)
            for _ in range(args.warmup):
                model(image)
            times = []
            for _ in range(args.iterations):
                torch.cuda.synchronize(device)
                measured = time.perf_counter()
                model(image)
                torch.cuda.synchronize(device)
                times.append((time.perf_counter() - measured) * 1000)
            latency = sum(times) / len(times)
            _emit(dict(gpu=torch.cuda.get_device_name(device), parameters=parameters, thop_gflops=gflops,
                       mean_forward_ms=latency, fps=1000 / latency,
                       batch=1, precision='FP16', imgsz=960, warmup=args.warmup, iterations=args.iterations))


if __name__ == '__main__':
    main()
