# Manojb Stable Diffusion 2.1 Base on MetaX C500

This Stable Diffusion 2.1 Base checkpoint generates 512 × 512 images
from text. Both platforms use ComfyUI 0.18.5, 50 Euler steps on the
normal schedule, guidance 7.5 and a CPU seed. The UNet runs in FP16
and the VAE decodes in BF16.
[Model weights](https://huggingface.co/Manojb/stable-diffusion-2-1-base/tree/0094d483a120f3f33dafbd187ea4aa60d10de75c)

Run from the repository root with the shared C500 image. The first run
downloads the pinned EMA checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/manojb_sd21_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100.
Both sets of images scored 0.71875 with the same evaluator.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model manojb_sd21_base
```
