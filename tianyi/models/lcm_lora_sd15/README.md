# LCM-LoRA for Stable Diffusion 1.5

The A100 runner loads the SD 1.5 EMA-only checkpoint using its original YAML, the Diffusers SD 1.5 architecture and the OpenAI CLIP-L/14 text encoder and tokenizer. It constructs the LCM scheduler and fuses the released LoRA on CUDA. Each source is converted to RGB and resized to 512 × 512 with Lanczos. Sampling requests four steps with strength 0.6, guidance 1.0 and the fixture's CUDA seed. The archived pipeline disabled the safety checker and feature extractor. [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/tree/cf2fced511dbe7e26c8d1d397e728fbab875db4b) · [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318) · [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/lcm_lora_sd15/run.sh \
  --image /workspace/tianyi/models/lcm_lora_sd15/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model lcm_lora_sd15
```

Archived run `M001065-edit-02` generated and scored all 50 images. Its ImgEdit Judge mean was **2.53/5 (0.506)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
