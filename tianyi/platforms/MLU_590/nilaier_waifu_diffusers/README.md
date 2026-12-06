# Nilaier Waifu Diffusers on MLU590

This Diffusers release packages the Waifu Diffusion 1.4 anime checkpoint and its bundled VAE. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/Nilaier/Waifu-Diffusers/tree/18564cece2475437b1182218562d482e54522931)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/nilaier_waifu_diffusers/sample.png`.

```sh
bash tianyi/platforms/MLU_590/nilaier_waifu_diffusers/run.sh \
  --prompt 'an anime illustration of a quiet railway station at sunset' --seed 42 --output /outputs/nilaier_waifu_diffusers/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.62500**, with 72/80 and 7/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nilaier_waifu_diffusers
```

Images, detector results and `geneval_metrics.json` go to `outputs/nilaier_waifu_diffusers/geneval100-mlu590/`.
