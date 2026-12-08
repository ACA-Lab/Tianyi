# SDXL PaperCutouts DreamBooth on MetaX C500

SDXL PaperCutouts DreamBooth adds a paper-cut style to SDXL 1.0. The runner downloads the base and adapter and applies the LoRA at scale 1. Both platforms use FP16, 512 × 512 images, eight Euler steps, CFG 5, and the same CUDA seed settings. [SDXL base weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [PaperCutouts LoRA](https://huggingface.co/Norod78/sdxl-PaperCutouts-Dreambooth/tree/4f79a0272997fe88d615b2a59ca1735a2c1f5019)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_paper_cutouts/run.sh \
  --prompt "A fox and pine trees made from layered paper cutouts" \
  --seed 42 --output /outputs/sdxl-paper-cutouts.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. Both C500 and A100 scored **0.21250**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_paper_cutouts
```
