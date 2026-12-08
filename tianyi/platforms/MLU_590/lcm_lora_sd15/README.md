# SD 1.5 LCM-LoRA on MLU590

LCM-LoRA adapts Stable Diffusion 1.5 for few-step image editing. The runner
fuses the released LoRA into the EMA-only base, resizes the RGB source to
512 × 512 with Lanczos, and uses the same LCM settings as the A100 evaluation.
It requests four steps with guidance 1.0 and strength 0.6. The runner downloads
the base from ModelScope and the LoRA and OpenAI CLIP weights from Hugging Face.
[LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/tree/cf2fced511dbe7e26c8d1d397e728fbab875db4b) · [Base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318) · [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

```sh
bash tianyi/platforms/MLU_590/lcm_lora_sd15/run.sh \
    --image /outputs/source.jpg --prompt 'Transfer the image into a hand-sculpted claymation style.' \
    --seed 42 --output /outputs/clay.png
```

The evaluation downloads the fixed 50-image ImgEdit subset and writes the
ImgEdit Judge score under `outputs/lcm_lora_sd15/imgedit50-mlu590`.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_lora_sd15
```
