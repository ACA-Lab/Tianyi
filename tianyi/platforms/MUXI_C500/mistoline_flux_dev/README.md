# MistoLine FLUX.dev on MetaX C500

[MistoLine](https://huggingface.co/TheMistoAI/MistoLine_Flux.dev) guides
FLUX.1-dev with edges from a reference photo. PiDiNet extracts the outline at
resolution 1024. The [A100 workflow](../../../models/mistoline_flux_dev/workflow.json)
sets the short edge to 768, control strength to 0.5 and guidance to 3.5
for 20 steps with an empty negative prompt.

## Inference

Use the [shared image](../whitebox_cartoonizer/README.md#inference) on a host
with AVX-512F and AVX-512DQ. Set `MUXI_RENDER_DEVICE` to the assigned render
node. Accept the [FLUX.1-dev license](https://huggingface.co/black-forest-labs/FLUX.1-dev)
and export `HF_TOKEN` with access to the base model. The runner downloads the
[weights](../../../models/mistoline_flux_dev/config.json) from Hugging Face
and patches a temporary copy of the [author's nodes](https://github.com/TheMistoAI/MistoControlNet-Flux-dev/tree/12931880cf5b9171b85e67eb194181f8baee770b#license).

Example input · [bench.jpg](../../../models/mistoline_flux_dev/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/mistoline_flux_dev/run.sh \
  --image /workspace/tianyi/models/mistoline_flux_dev/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval runner](../../../../evaluation/geneval/MUXI_C500.md#mistoline-fluxdev-on-c500)
downloads the COCO photos and prepares an outline for each of the first 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mistoline_flux_dev
```
