# SRKay Man

SRKay Man is a Stable Diffusion text-to-image checkpoint.

## Inference

The launcher downloads the weights from Hugging Face and loads the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generates 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Xhaheen/srkay-man_6-1-2022/tree/2f850e80389cace4e47b94381be012c246c19429) · [Generation settings](config.json)

```bash
bash tianyi/models/srkay_man/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/srkay_man/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate.py --model srkay_man --full
```
