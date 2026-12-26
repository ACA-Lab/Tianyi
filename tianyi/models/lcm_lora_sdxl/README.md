# LCM-LoRA for SDXL image-to-image

The A100 runner loads the FP16 variant of Stable Diffusion XL Base 1.0 and constructs the LCM scheduler from the base scheduler configuration. It moves the pipeline to CUDA before loading and fusing the released LoRA. Each source is converted to RGB and resized to 1024 × 1024 with Lanczos. Sampling requests four steps with strength 0.6, guidance 1.0 and the fixture's CUDA seed. The pipeline disables watermarking. [Target revision](https://huggingface.co/latent-consistency/lcm-lora-sdxl/tree/a18548dd4956b174ec5b0d78d340c8dae0a129cd) · [Base revision](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/lcm_lora_sdxl/run.sh \
  --image /workspace/tianyi/models/lcm_lora_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model lcm_lora_sdxl
```

Archived run `M001066-edit-01` generated and scored all 50 images. Its ImgEdit Judge mean was **2.63/5 (0.526)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
