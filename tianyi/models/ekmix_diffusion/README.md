# Ekmix Diffusion

The archived 100-prompt A100 run used the released Diffusers UNet, text encoder and VAE, and supplied the missing tokenizer from Stable Diffusion v1.5. It generated 512 × 512 images in FP16 with 50 DDIM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/EK12317/Ekmix-Diffusion/tree/5ea7742a08855c4a86f89167505b96e36b69ae99) · [Stable Diffusion v1.5 tokenizer](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc) · [Generation settings](config.json)

```bash
bash tianyi/models/ekmix_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ekmix_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.725**, with 76 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model ekmix_diffusion
```
