Vision Intelligence Lab --- Architecture

Status: Architecture approved; implementation pending

Development branch: develop

Project type: Computer Vision / Machine Learning Engineering

1\. Project vision

Vision Intelligence Lab evolves the original real-time object-detection

college project into a modular computer-vision experimentation and

application platform.



The project aims to demonstrate both Machine Learning Engineering and

Data Science capabilities through:

\- Modern computer-vision architectures and model comparisons.

\- Actual model training and fine-tuning.

\- Dataset engineering and reproducible experiments.

\- Quantitative evaluation and error analysis.

\- Multi-object tracking and segmentation.

\- Open-vocabulary and vision-language capabilities.

\- Inference optimization and application integration.

YOLOv3 will remain the historical baseline against which newer

approaches can be evaluated.

2\. Design principles

1\. Modularity: Models, training, evaluation and inference must

&#x20;  remain independently replaceable.

2\. Reproducibility: Experiments must record configurations, model

&#x20;  versions, datasets, metrics and relevant environment details.

3\. Evidence-based model selection: Models must be selected using

&#x20;  measured accuracy, robustness, performance and resource

&#x20;  requirements.

4\. Hardware awareness: Local execution must respect the available

&#x20;  CPU, integrated GPU and memory constraints.

5\. Incremental development: Implement and validate one manageable

&#x20;  component at a time.

6\. Cost control: Use free tools and infrastructure only.

7\. Data separation: Large datasets, temporary checkpoints and

&#x20;  generated outputs must not enter Git.

8\. Maintainability: Prefer clear interfaces, configuration-driven

&#x20;  behavior, validation and automated tests.

3\. Target architecture

The platform consists of six logical subsystems.

3.1 Data Engineering

Responsibilities: - Dataset acquisition and organization. - Annotation

loading and validation. - Dataset splitting and version tracking. -

Image preprocessing and augmentation. - Class-distribution analysis. -

Dataset quality checks.



Initial annotation format: COCO-compatible annotations, with adapters

where model-specific formats are required.

3.2 Model Laboratory

Responsibilities: - Model loading and configuration. - Pretrained

inference. - Training and fine-tuning. - Checkpoint management. -

Experiment configuration. - Model export.



Primary model candidates:



&#x20; Model          Purpose

&#x20; YOLO26n        Primary object detector

RF-DETR Nano   Transformer-based detector comparison

YOLOv3         Historical baseline

YOLO26n-seg    Instance segmentation



Both YOLO26n and RF-DETR Nano are intended to receive actual fine-tuning

experiments, subject to compute feasibility.

3.3 Evaluation Laboratory

Responsibilities: - Standardized validation. - Detection and

segmentation metrics. - Model benchmarking. - Error analysis. -

Experiment comparison. - Evaluation report generation.



Detection metrics: - Precision and recall. - mAP50. - mAP50-95. -

Per-class performance.



Segmentation metrics: - Mask precision and recall. - Mask mAP.



Tracking metrics: - HOTA. - IDF1. - Identity switches. - Track

fragmentation.



Performance metrics: - Inference latency. - FPS. - CPU and memory

consumption. - Parameter count and checkpoint size.



Evaluation must use consistent datasets, preprocessing, input dimensions

and measurement conditions wherever comparisons are made.

3.4 Vision Capabilities

The platform will progressively support:



&#x20; Capability                  Primary approach            Optional comparison

&#x20; Object detection            YOLO26n                     RF-DETR Nano

Face landmarks              MediaPipe Face Landmarker   ---

Multi-object tracking       ByteTrack                   BoT-SORT

Instance segmentation       YOLO26n-seg                 SAM 2 / SAM 3.1

Open-vocabulary detection   YOLO-World                  Grounding DINO

Visual understanding        Florence-2 Base             ---



Advanced foundation models will initially remain optional experiments

rather than mandatory real-time dependencies.

3.5 Inference Engine

The inference layer will provide a consistent interface for running

supported models.



Candidate runtimes: - PyTorch. - ONNX Runtime. - OpenVINO. - Existing

OpenCV DNN implementation for the historical baseline.



Runtime comparisons must use equivalent model weights and controlled

input conditions.



CPU execution is the dependable local target. Intel integrated GPU

acceleration is experimental and must not be assumed to improve

performance.

3.6 Unified Application

A single application will expose the platform's capabilities.



Planned inputs: - Live webcam. - Video files. - Still images.



Planned functionality: - Object detection. - Face landmark

visualization. - Multi-object tracking. - Instance segmentation. -

Optional text-prompted detection. - Experiment and model comparisons. -

Performance visualization.



The application must remain separate from training and evaluation

internals. Heavy training operations should not block interactive

inference.

4\. Training and experiment strategy

The initial experiment sequence is:



&#x20; Experiment   Description

&#x20; E0           Reproducible YOLOv3 baseline

E1           Pretrained YOLO26n evaluation

E2           Pretrained RF-DETR Nano evaluation

E3           YOLO26n fine-tuning

E4           RF-DETR Nano fine-tuning, subject to feasibility

E5           Optimized inference comparison



Every experiment should record: - Experiment identifier. - Model

architecture and version. - Pretrained checkpoint source. - Dataset and

split identifiers. - Training and validation configuration. - Random

seed where applicable. - Software and hardware environment. - Training

duration. - Evaluation metrics. - Output checkpoint location.



Pretrained and fine-tuned models must be evaluated against the same

independent test data.



Special care is required when using COCO-derived pretrained models:

evaluating on data that contributed to pretraining does not establish

generalization to unseen data.



Training should support checkpointing and resumption so that free cloud

GPU sessions can be used efficiently.

5\. Dataset and artifact storage

Large datasets and temporary artifacts must remain outside Git.



Planned local storage locations:

\- datasets/: downloaded and prepared datasets.

\- checkpoints/: temporary and selected model weights.

\- outputs/: predictions, reports, plots and experiment artifacts.

These directories must be excluded from version control.



Git should retain: - Dataset preparation scripts. - Annotation schemas

and validation logic. - Dataset documentation and provenance. -

Experiment configurations. - Evaluation scripts. - Metrics and selected

lightweight reports. - Model references and artifact metadata.



Selected model artifacts may be stored separately from the repository

when their size or licensing makes Git unsuitable.



Dataset and checkpoint locations should be configurable rather than

hardcoded.

6\. Technology strategy

&#x20; Area                        Candidate technology

&#x20; Core language               Python

Image processing            OpenCV, NumPy

Deep learning               PyTorch

Object detection training   Ultralytics

Transformer detector        RF-DETR

Face landmarks              MediaPipe Tasks

Tracking                    ByteTrack

Inference optimization      OpenVINO, ONNX Runtime

Experiment visualization    TensorBoard

Testing                     pytest



Dependencies should be isolated into suitable project environments.

Model-specific dependencies must not be installed indiscriminately into

the existing environment.



Licenses and model-weight terms must be checked before adoption.

Open-source licensing is acceptable, including AGPL-3.0, but each

dependency's obligations must be documented.

7\. Hardware and infrastructure constraints

Known development hardware:

\- Lenovo ThinkBook 14 G2 ITL.

\- Intel Core i5-1135G7.

\- Intel Iris Xe integrated graphics.

\- Approximately 16 GB RAM.

\- No CUDA-capable NVIDIA GPU.

\- Windows 11.

\- Python 3.12.10.

\- OpenCV 4.11.0.

Constraints:

\- No BIOS, driver, Windows or system-setting modifications.

\- No changes to the laptop outside explicitly approved project-local

&#x20; operations.

\- No paid hosting, cloud GPUs, APIs or subscriptions.

\- Local CPU inference is the dependable baseline.

\- Free cloud GPU sessions may be used when available.

\- All training workflows must account for interruptions and limited

&#x20; compute.

Any software installation or environment change requires prior

discussion and approval.

8\. Target repository organization

The following is the intended organization. It will be introduced

incrementally rather than created all at once.

Vision-Intelligence-Lab/

│

├── configs/

│   ├── detection/

│   ├── segmentation/

│   ├── tracking/

│   └── experiments/

│

├── src/

│   └── vision\_lab/

│       ├── data/

│       ├── models/

│       ├── training/

│       ├── evaluation/

│       ├── inference/

│       ├── tracking/

│       ├── pipelines/

│       └── application/

│

├── scripts/

├── tests/

├── docs/

├── requirements/

│

├── datasets/       # Excluded from Git

├── checkpoints/    # Excluded from Git

├── outputs/        # Excluded from Git

│

├── README.md

└── .gitignore

9\. Development roadmap

Phase 1 --- Foundation and cleanup

Completed. Original project cleanup, dependency pinning, security

improvements and Git hygiene.

Phase 2 --- Technical audit and architecture

Completed. Hardware inventory, model research, runtime assessment and

architecture decisions.

Phase 3 --- ML environment and data pipeline

Establish isolated environments, dataset organization, annotation

validation and reproducible data preparation.

Phase 4 --- Modern detection baseline

Integrate YOLO26n and compare it with the existing YOLOv3 baseline.

Phase 5 --- Model training

Fine-tune YOLO26n and RF-DETR Nano, subject to compute feasibility.

Compare pretrained and fine-tuned performance.

Phase 6 --- Architecture comparison

Evaluate detector trade-offs and select models based on experimental

evidence.

Phase 7 --- Advanced vision capabilities

Introduce face landmarks, tracking, segmentation and open-vocabulary

detection incrementally.

Phase 8 --- Inference optimization and application

Evaluate inference runtimes and integrate supported capabilities into

the unified application.

Phase 9 --- Professionalization

Complete automated testing, technical documentation, experiment reports

and portfolio presentation.

10\. Git and change-management policy

\- master remains the stable branch.

\- develop is the active development branch.

\- No merge into master without explicit approval.

\- Keep commits small and descriptive.

\- Do not commit datasets, credentials or large temporary model

&#x20; artifacts.

\- Discuss each task before implementation.

\- Obtain approval before modifying repository files.

\- Validate changes before proceeding to the next task.

11\. Definition of project success

Vision Intelligence Lab will be considered successful when it

demonstrates:

1\. Reproducible modern object detection.

2\. Actual fine-tuning of both selected detector architectures.

3\. Quantitative pretrained-versus-fine-tuned comparisons.

4\. Documented dataset engineering and evaluation.

5\. At least one practical advanced vision capability beyond basic

&#x20;  detection.

6\. Measured inference optimization.

7\. A unified, maintainable application.

8\. Automated tests and professional documentation.

9\. Reproducible results using free infrastructure.

The final objective is not to include the largest number of models. It

is to demonstrate that models can be selected, trained, evaluated,

optimized and integrated through sound engineering and experimental

reasoning.

