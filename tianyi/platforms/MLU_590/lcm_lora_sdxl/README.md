# LCM-LoRA for SDXL on MLU590

[LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdxl/tree/a18548dd4956b174ec5b0d78d340c8dae0a129cd) lets [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) edit photos in a few steps. The first run downloads both checkpoints from Hugging Face and fuses the adapter into the FP16 pipeline.

## Inference

Save the source photo as `outputs/source.jpg` and run from the repository root.

```bash
bash tianyi/platforms/MLU_590/lcm_lora_sdxl/run.sh \
    --image /outputs/source.jpg --prompt 'Turn the photo into a clay sculpture' \
    --seed 42 --output /outputs/clay.png
```

The runner resizes the entire photo to 1024 × 1024 with Lanczos. It requests four LCM steps with guidance 1.0 and strength 0.6.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_lora_sdxl
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 image and instruction pairs and seeds 42–91 as the [A100 run](../../../models/lcm_lora_sdxl/README.md). The normalized Judge scores were **0.502** on MLU590 and **0.526** on A100.

Results go to `outputs/lcm_lora_sdxl/imgedit50-mlu590/metrics.json`.
