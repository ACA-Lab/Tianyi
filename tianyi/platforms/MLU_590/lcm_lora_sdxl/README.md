# SDXL LCM-LoRA on MLU590

LCM-LoRA adapts SDXL Base 1.0 for few-step image editing. The runner fuses the
LoRA into the FP16 base and resizes the full RGB source to 1024 × 1024 with
Lanczos. It uses four LCM steps, guidance 1.0 and strength 0.6, as in the A100
evaluation. Both weight sets download from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/lcm_lora_sdxl/run.sh \
    --image /outputs/source.jpg --prompt 'Transfer the image into a hand-sculpted claymation style.' \
    --seed 42 --output /outputs/clay.png
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_lora_sdxl
```

The ImgEdit evaluator downloads and scores the same 50 cases used by A100.
[SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdxl/tree/a18548dd4956b174ec5b0d78d340c8dae0a129cd)
