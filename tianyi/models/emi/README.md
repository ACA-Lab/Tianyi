# Emi

Generate a 512 × 512 image with AI Picasso's Emi SDXL model on one A100. The archived benchmark used both text encoders, the bundled UNet and VAE, 50 Euler steps, guidance scale 7.5 and an empty negative prompt. A CPU generator supplies the noise for each seed. [Model release](https://huggingface.co/aipicasso/emi/tree/ad12ad24db1a7447aa60d54c375a1413a53c7e67) · [Generation settings](config.json)

Request access to AI Picasso's model repository and sign in to Hugging Face on the host. The launcher uses the mounted Hugging Face cache when downloading the components. [Model access and license](https://huggingface.co/aipicasso/emi)

```bash
bash tianyi/models/emi/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/emi/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived GenEval score was **0.6**, with 68 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model emi
```
