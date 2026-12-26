# T5B Z-Image-Turbo FP8 on MLU590

T5B publishes an E4M3 denoiser for Z-Image-Turbo. The launcher downloads the checkpoint, converts it to BF16 once, and checks the converted file against the archived hash. The denoiser, the official Turbo text encoder, and the VAE run on MLU590. [FP8 checkpoint](https://huggingface.co/T5B/Z-Image-Turbo-FP8/tree/e523072dbf1bcc797fcd1908d331a4905e278ab8) · [Turbo components](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)

## Inference

The default run produces a 512 × 512 image in 50 steps with CFG 7.5 and zero negative conditioning. Set `HF_HOME` to put the download and conversion cache on your data disk.

```sh
bash tianyi/platforms/MLU_590/t5b_z_image_turbo_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/t5b_z_image_turbo_fp8/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived score was **0.775**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model t5b_z_image_turbo_fp8
```
