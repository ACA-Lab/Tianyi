# MistoLine FLUX.dev on MLU590

[MistoLine](https://huggingface.co/TheMistoAI/MistoLine_Flux.dev/tree/3baeab6e6dca1be3eec699184cbb5be2efd4bad4) guides FLUX.1-dev with a prompt and a line drawing. PiDiNet extracts the edges from a photo at resolution 1024. The [publisher’s nodes](https://github.com/TheMistoAI/MistoControlNet-Flux-dev/tree/12931880cf5b9171b85e67eb194181f8baee770b) resize the short edge to 768 and crop both dimensions to multiples of 16.

## Inference

Accept the [FLUX.1-dev license](https://huggingface.co/black-forest-labs/FLUX.1-dev) and set `HF_TOKEN`. Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run retrieves the [weights](../../../models/mistoline_flux_dev/config.json) from Hugging Face. The [A100 workflow](../../../models/mistoline_flux_dev/workflow.json) uses 20 steps, guidance 3.5 and control strength 0.5.

Example input · [bench.jpg](../../../models/mistoline_flux_dev/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/mistoline_flux_dev/run.sh \
  --image /workspace/tianyi/models/mistoline_flux_dev/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/mistoline_flux_dev/bench.png
```

## Evaluation

Prepare the 100 matched COCO outlines once on A100 and share `$HF_HOME/tianyi/pidinet-1024` with the MLU host. For uncached photos PiDiNet runs locally on MLU.

```sh
bash scripts/run_a100.sh a100-cu124-pidinet /opt/comfy/bin/python -m evaluation.geneval.prepare_pidinet
```

[GenEval](../../../../evaluation/geneval/README.md) scored 33/80 single-object and 2/20 two-object matches on the CPU. Mean category accuracy was **0.25625** on MLU590 and **0.25000** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mistoline_flux_dev
```
