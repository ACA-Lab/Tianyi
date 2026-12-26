# Z-Image-Turbo SDA on MLU590

SDA is a LoKr adapter for Z-Image-Turbo. The launcher merges its 240 factor pairs on CPU in FP32, then runs the BF16 pipeline on one MLU590. The default run uses 512 × 512 images, eight FlowMatch Euler steps, and no classifier-free guidance. [Base checkpoint](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · [Adapter](https://huggingface.co/F16/z-image-turbo-sda/tree/41a61f7c06155a681a04a1c8f775243393ed64d8)

## Inference

The shared image downloads both pinned checkpoints on first use.

```sh
bash tianyi/platforms/MLU_590/z_image_turbo_sda/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/z_image_turbo_sda/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.81875**, with 79/80 single-object and 13/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_sda
```
