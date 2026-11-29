# LDG-YOLO

LDG-YOLO extends YOLO11s for tiny rider-head detection and offline assisted-screening evaluation. This repository implements the model and training and evaluation recipes from the CSCWD manuscript.

## Model

- **SDRE** adds directional residual blocks after backbone C3k2 layers L2, L4, L6 and L8 with strip kernels 3, 5, 7 and 11.
- **CDSF** combines semantic descriptors and a parameter-free local detail ratio at L12, L15, L18, L21 and L24. Gate channels follow the YAML input order. At L24, gate A weights upsampled P3 and gate B weights the shallow P2 backbone input.
- **FP32 DySample** uses residual dynamic sampling at L11, L14 and L23. Detection runs on strides 4, 8, 16 and 32. The P2 output enters the detection head directly.
- **SVA** selects safe 1.6× and 2.0× crop plans from training annotations, then samples them online with probability 0.30 for eligible images.

## Install

Use Python 3.10 or newer. For CUDA, install a PyTorch and torchvision build compatible with your GPU and driver first. Then install the package from this checkout.

```sh
python -m pip install -e .
ldg-yolo inspect
```

The three-class model has 9,957,609 parameters. The reference run used Ultralytics 8.3.138.

## RiderHead

Prepare a YOLO dataset YAML with `train` and `val` paths and the three classes in this order: `Cyclists`, `helmet`, `no helmet`. See `ldg_yolo/configs/riderhead.example.yaml`. Generate the crop plan from the training images and their labels.

```sh
ldg-yolo prepare-sva --images data/RiderHead/train/images \
  --labels data/RiderHead/train/labels --output runs/riderhead-sva-manifest.json

ldg-yolo train --data data/RiderHead/data.yaml --model ldg-yolo --recipe riderhead \
  --sva-manifest runs/riderhead-sva-manifest.json --pretrained weights/yolo11s.pt \
  --device 0 --name riderhead-ldg
```

The RiderHead recipe uses 960×960, 300 epochs, seed 43, AdamW, 32 images per step and a nominal batch size of 64. Mosaic probability is 0.15 and Mosaic closes for the final 10 epochs. The selected `weights/best960.pt` maximizes square FP32 validation mAP50–95, with ties going to the earliest epoch. The official COCO checkpoint initializes new runs. To match the exact historical starting tensors, use `--initial-state` with the corresponding exported initialization checkpoint in place of `--pretrained`.

Use `--model yolo11s` or `--model ordinary-p2` to train the corresponding controls. The `--sva off` RiderHead setting disables safe-view sampling and light Mosaic.

## Public datasets

Prepare VisDrone2019 and TinyPerson in YOLO detection format. The TinyPerson experiment uses a single `person` class. Run both `--model yolo11s` and `--model ldg-yolo` with the same public-data configuration.

```sh
ldg-yolo train --data data/VisDrone2019/data.yaml --model ldg-yolo \
  --recipe public --sva off --pretrained weights/yolo11s.pt --device 0 --name visdrone-ldg
```

## Evaluate and predict

Use a portable `best960.pt` produced by `ldg-yolo train` or a matching exported checkpoint. Both `val` and `workload` use the `val` split from the dataset YAML for AP and offline review-queue evaluation, respectively. Use `--max-det 1000` when evaluating the public-data checkpoints.

```sh
ldg-yolo val --weights runs/riderhead-ldg/weights/best960.pt --data data/RiderHead/data.yaml
ldg-yolo workload --weights runs/riderhead-ldg/weights/best960.pt --data data/RiderHead/data.yaml
ldg-yolo predict --weights runs/riderhead-ldg/weights/best960.pt --source path/to/image.jpg
ldg-yolo benchmark --weights runs/riderhead-ldg/weights/best960.pt
```

The selected RiderHead model (epoch 119) reaches 78.19% mAP50 and 48.27% mAP50–95 on 467 validation images. At 0.25 FPPI, it detects 369 of 603 bare heads and yields 1.31 candidate crops per true positive.

Use `ldg-yolo queue --weights ... --source ... --output ... --conf ...` to export confidence-ranked, context-padded review crops. Set `--conf` to the threshold printed by the validation `workload` command at your selected FPPI budget.

## Acknowledgments

The detector uses [Ultralytics](https://github.com/ultralytics/ultralytics). SDRE incorporates the directional depthwise decomposition from [InceptionNeXt](https://github.com/sail-sg/inceptionnext/tree/3f9769c6b3fcf903d1dc2f436eddc6963cacb535), and the upsampling block incorporates [DySample](https://github.com/tiny-smart/dysample/tree/81a1de5caa95d55a0f5488425fa53ec7ef47f8f0). The upstream license texts are in `licenses/`.
