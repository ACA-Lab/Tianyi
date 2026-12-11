# Stable Diffusion 3.5 Medium Q4_K_M on MLU590

This ComfyUI workflow loads city96's Q4_K_M quantization of Stable Diffusion 3.5 Medium. It generates 1024 × 1024 images using 28 Euler steps, the simple schedule, guidance 4.5 and a CPU seed generator. The launcher downloads the GGUF and text encoders on first use. [GGUF checkpoint](https://huggingface.co/city96/stable-diffusion-3.5-medium-gguf/tree/5aeb282c48bfe54f6557062640f65684811536c8) · [CLIP-G and VAE](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large/files?Revision=fb4d51964b8960db21fe289a1bd2cf9da513d6a5)

## Inference

```sh
tianyi/platforms/MLU_590/sd35_medium_q4_k_m/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_medium_q4_k_m
```

MLU590 and A100 both scored 0.86875 on the same 100 GenEval prompts.
