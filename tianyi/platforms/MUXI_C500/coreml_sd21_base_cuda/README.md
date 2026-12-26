# Stable Diffusion 2.1 Base ComfyUI on MetaX C500

This ComfyUI workflow uses the upstream Stable Diffusion 2.1 Base EMA
checkpoint to generate 512 × 512 images. Both platforms use FP16 denoising
and text encoding, a BF16 VAE, 50 Euler steps with the normal scheduler,
guidance 7.5 and a CPU seed.
[Core ML model card](https://huggingface.co/coreml-community/coreml-stable-diffusion-2-1-base) ·
[EMA weights](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base/files?Revision=b44e215aef84c7896415a2f82459cba9cc3cdfb9)

Run inference from the repository root with the shared MUXI C500 image.
The first run downloads the pinned checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/coreml_sd21_base_cuda/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. The mean
category accuracy was 0.73125 on A100 and 0.73750 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model coreml_sd21_base_cuda
```
