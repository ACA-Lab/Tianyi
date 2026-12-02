# Tianyi

Tianyi publishes A100 inference code and the evaluations used to measure each model. Each model has its own directory with its inference code, configuration and launch script.

| Model | Inference code | Run inference | Score generated images | GenEval (100 prompts) |
| --- | --- | --- | --- | ---: |
| [HighRiseMixV2 (M000001)](tianyi/models/highrise_mix/) | [infer.py](tianyi/models/highrise_mix/infer.py) | [run.sh](tianyi/models/highrise_mix/run.sh) | [score.sh](evaluation/geneval/score.sh) | 0.68125 |

## Inference

From the repository root on an NVIDIA GPU host with Docker and NVIDIA Container Toolkit:

```bash
bash tianyi/models/highrise_mix/run.sh
```

The first run builds the inference image and downloads the weights from Hugging Face. The example writes `outputs/highrise_mix/bench.png`.

## Evaluation

The [GenEval generation script](evaluation/geneval/generate.sh) runs inference on the benchmark prompts. The [scoring script](evaluation/geneval/score.sh) reads those images and writes per-image results and the aggregate score. [Evaluation commands](evaluation/geneval/README.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| [tianyi/models/](tianyi/models/) | One directory per model, with a runnable example |
| [evaluation/](evaluation/) | Benchmark inputs, generation and scoring commands |
| [dockerfiles/](dockerfiles/) | A100 image definitions and software dependencies |
| [scripts/](scripts/) | Shared Docker launcher |
| [docs/a100/](docs/a100/) | Historical model inventory and runtime versions |
