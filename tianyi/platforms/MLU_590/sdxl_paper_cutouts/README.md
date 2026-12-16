# SDXL PaperCutouts DreamBooth on MLU590

[PaperCutouts](https://huggingface.co/Norod78/sdxl-PaperCutouts-Dreambooth/tree/4f79a0272997fe88d615b2a59ca1735a2c1f5019) is a LoRA for layered paper illustrations. It runs on [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) at scale 1.0. Both weights download from Hugging Face on first use.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The [A100 configuration](../../../models/sdxl_paper_cutouts/config.json) uses FP16, eight Euler steps, guidance 5 and an empty negative prompt at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/sdxl_paper_cutouts/run.sh \
    --prompt 'a paper cutout of a forest at sunset' --seed 42 --output /outputs/sdxl_paper_cutouts/forest.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_paper_cutouts
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. The CPU detector counted 26/80 single-object and 2/20 two-object images correct on both platforms, for a score of **0.2125**.
