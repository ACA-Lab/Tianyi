# Waifu Diffusion v1.4 E1 on MLU590

[Waifu Diffusion v1.4](https://huggingface.co/hakurei/waifu-diffusion-v1-4) is a text-to-image model for anime illustrations. The UNet, CLIP text encoder and VAE all come from the E1 checkpoint. Inference uses FP16 with FP32 VAE decoding.

## Inference

Run from the repository root. The first run downloads E1 from Hugging Face and the SD 2 configuration and tokenizer files from ModelScope. The [shared configuration](../../../models/waifu_diffusion_v1_4/config.json) uses PNDM with v-prediction, 50 steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/waifu_diffusion_v1_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu_diffusion_v1_4/bench.png
```

## GenEval

The [100-prompt evaluation](../../../../evaluation/geneval/README.md) generates one 512 × 512 image per prompt with CPU seeds 42 through 141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model waifu_diffusion_v1_4
```

Both platforms passed 1 of 80 single-object prompts and 0 of 20 two-object
prompts. The mean category accuracy was **0.00625** on each platform.
