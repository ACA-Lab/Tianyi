# Shuttle 3 Diffusion Q8_0 on MLU590

Shuttle 3 Diffusion is a FLUX text-to-image model. This entry loads the author's Q8_0 transformer and dequantizes it once to BF16 using the original GGUF conversion. Denoising runs on one MLU590 with model CPU offload. The shared configuration uses 1024 × 1024 pixels, four FlowMatch Euler steps, and a CPU random generator. [Hugging Face](https://huggingface.co/shuttleai/shuttle-3-diffusion-GGUF/tree/225489fe7b8c61352ecffa51cf2b8a002011efb8) · [Configuration](../../../models/shuttle_3_diffusion_q8_0/config.json)

```sh
bash tianyi/platforms/MLU_590/shuttle_3_diffusion_q8_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shuttle_3_diffusion_q8_0/bench.png
```

On the shared 100-prompt GenEval run, MLU590 scored **0.86250** and A100 scored **0.84375**. The evaluator generates images on MLU590 and scores them on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shuttle_3_diffusion_q8_0
```
