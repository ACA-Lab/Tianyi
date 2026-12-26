# Small Stable Diffusion v0 on MLU590

OFA-Sys distilled the Stable Diffusion UNet for a smaller text-to-image model. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 DPM-Solver multistep steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/OFA-Sys/small-stable-diffusion-v0/tree/38e10e5e71e8fbf717a47a81e7543cd01c1a8140)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/small_stable_diffusion_v0/sample.png`.

```sh
bash tianyi/platforms/MLU_590/small_stable_diffusion_v0/run.sh \
  --prompt 'a paper boat on a garden pond' --seed 42 --output /outputs/small_stable_diffusion_v0/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.56250**, with 74/80 and 4/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model small_stable_diffusion_v0
```

Images, detector results and `geneval_metrics.json` go to `outputs/small_stable_diffusion_v0/geneval100-mlu590/`.
