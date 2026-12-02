# Waifu Diffusion v1.3

The archived A100 run loaded the released single-file checkpoint with the Stable Diffusion v1 configuration and a separate CLIP encoder and tokenizer. Three A100s were visible. The runtime placed the UNet and VAE on device 0, the text encoder on device 1, and no model component on device 2. It generated 512 × 512 images in FP16 with 20 PNDM steps, guidance scale 7.5 and a seeded CPU generator. [Model release](https://huggingface.co/hakurei/waifu-diffusion-v1-3/tree/90a6846ef096afab7025de9572599ad532b496fa) · [Generation settings](config.json)

```bash
bash tianyi/models/waifu_diffusion_v1_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu_diffusion_v1_3/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6**, with 72 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model waifu_diffusion_v1_3
```
