# LCM-LoRA for SD 1.5 on MLU590

[LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/tree/cf2fced511dbe7e26c8d1d397e728fbab875db4b) edits photos with Stable Diffusion 1.5 in a few steps. The runner loads the EMA-only [Base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318) from ModelScope and downloads the adapter and [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) text encoder from Hugging Face.

## Inference

Example input · [castle.jpg](../../../models/lcm_lora_sd15/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/lcm_lora_sd15/run.sh \
  --image /workspace/tianyi/models/lcm_lora_sd15/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The runner resizes the full image to 512 × 512 with Lanczos. It requests 4 LCM steps with guidance 1.0 and strength 0.6.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_lora_sd15
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 image and instruction pairs and seeds 42–91 as the [A100 run](../../../models/lcm_lora_sd15/README.md). The Judge writes its normalized score to `outputs/lcm_lora_sd15/imgedit50-mlu590/metrics.json`.
