# StableDiffusionVN FLUX Dev v1

Generate an image from the all-in-one FLUX Dev v1 checkpoint on one A100. The ComfyUI graph uses the same text conditioning for the positive and negative inputs, CFG 1, 20 Euler steps and the simple schedule at 512 × 512. [Checkpoint](https://huggingface.co/StableDiffusionVN/Flux/tree/73676cc30fb036cb8d2d88d4b309175a62563b39) · [Workflow](workflow.json)

```sh
bash tianyi/models/sdvn_flux_dev_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdvn_flux_dev_v1/bench.png
```

The archived run evaluated 100 GenEval prompts. The official detector accepted 79/80 single-object images and 15/20 two-object images. Mean category accuracy was **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sdvn_flux_dev_v1
```
