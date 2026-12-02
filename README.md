# Tianyi

Tianyi publishes A100 inference code and the evaluations used to measure each model. Each model has its own directory with its inference code, configuration and launch script.

| Model | Task | Evaluation | Score |
| --- | --- | --- | ---: |
| [HighRiseMixV2 (M000001)](tianyi/models/highrise_mix/) | Text to image | GenEval, first 100 prompts | 0.68125 |

## Run HighRiseMixV2

From the repository root on an NVIDIA GPU host with Docker and NVIDIA Container Toolkit:

```bash
bash tianyi/models/highrise_mix/run.sh
```

The first run builds the inference image and downloads the weights from Hugging Face. The example writes `outputs/highrise_mix/bench.png`.

## Repository layout

| Directory | Contents |
| --- | --- |
| [tianyi/models/](tianyi/models/) | One directory per model, with a runnable example |
| [evaluation/](evaluation/) | Benchmark inputs, generation and scoring commands |
| [dockerfiles/](dockerfiles/) | A100 image definitions and software dependencies |
| [scripts/](scripts/) | Shared Docker launcher |
| [docs/a100/](docs/a100/) | Historical model inventory and runtime versions |
