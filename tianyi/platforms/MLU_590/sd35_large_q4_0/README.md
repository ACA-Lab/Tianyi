# Stable Diffusion 3.5 Large Q4_0 on MLU590

This ComfyUI workflow loads city96's Q4_0 version of Stable Diffusion 3.5 Large. The A100 workflow places the text encoders on a second device. The MLU launcher places them on the same card as the denoiser. Both use 1024 × 1024 images, 28 Euler steps, the simple schedule, guidance 4.5 and shift 3.0. [GGUF checkpoint](https://huggingface.co/city96/stable-diffusion-3.5-large-gguf/tree/a2f64f3850d78119dbdae7fb81466fb1e2d8e8bd)

## Inference

```sh
tianyi/platforms/MLU_590/sd35_large_q4_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_large_q4_0
```

MLU590 and A100 both scored 0.975 on the same 100 GenEval prompts.
