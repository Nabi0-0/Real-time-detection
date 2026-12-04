# Vision Intelligence Lab — Environment Setup

## Environment
- Python: 3.12.10
- Virtual environment: `.venv-vision`
- Hardware: CPU-only; no CUDA GPU
- Existing `.venv` remains unchanged.

## Verified dependencies

| Package | Version |
|---|---|
| PyTorch | 2.14.1+cpu |
| TorchVision | 0.29.1+cpu |
| Ultralytics | 8.4.217 |
| RF-DETR | 1.12.1 |
| OpenCV | 5.1.0 |

`pip check` passed with no broken requirements.

## Setup

Create environment:
`py -3.12 -m venv .venv-vision`

Install CPU-only PyTorch:
`& .\.venv-vision\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu`

Install core dependencies:
`& .\.venv-vision\Scripts\python.exe -m pip install -r requirements-vision.txt`

## Checkpoint locations

- YOLO26n: `.venv-vision/model-cache/yolo26n.pt`
- RF-DETR Nano: `.venv-vision/model-cache/roboflow/rf-detr-nano.pth`

RF-DETR cache variable:
`$env:RF_HOME = Join-Path (Get-Location) '.venv-vision\model-cache\roboflow'`

Ultralytics configuration variable:
`$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) '.venv-vision\model-cache\config'`

## Verified inference

Both pretrained models successfully completed CPU inference on the bundled Ultralytics `bus.jpg` image.

### YOLO26n
- CPU inference succeeded.
- Five detections returned.

### RF-DETR Nano
- CPU inference succeeded.
- Initialization and download: approximately 70.28 seconds.
- Single-image inference: approximately 1.30 seconds.
- Five detections returned.
- Bounding-box shape: `(5, 4)`.
- Checkpoint MD5 validation succeeded.

These are smoke tests, not controlled performance benchmarks.

## Training dependencies

Training dependencies are listed separately in `requirements-vision-train.txt`. They are not installed in the current environment.

Training setup will be evaluated separately for a suitable free cloud-GPU option.

## Pending work
- Dataset selection and preparation.
- Fine-tuning.
- Controlled model benchmarking.

