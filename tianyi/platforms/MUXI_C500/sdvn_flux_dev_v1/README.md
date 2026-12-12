# StableDiffusionVN FLUX Dev v1 on MetaX C500

[FLUX Dev v1](https://huggingface.co/StableDiffusionVN/Flux/tree/73676cc30fb036cb8d2d88d4b309175a62563b39)
generates 512 × 512 images from text. The [A100 workflow](../../../models/sdvn_flux_dev_v1/workflow.json)
feeds the same prompt to both conditioning inputs and runs 20 Euler steps
with CFG 1 and the simple schedule.

## Inference

Run from the repository root with the shared C500 image. The first run
downloads the all-in-one checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/sdvn_flux_dev_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdvn_flux_dev_v1/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
and score the images on CPU. The overall score averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdvn_flux_dev_v1
```
