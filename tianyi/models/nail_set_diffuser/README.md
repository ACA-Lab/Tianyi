# Nail Set Diffuser

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/ringhyacinth/nail-set-diffuser/tree/a57d1ec102623f73f915af1e858ac01b2bc9e071) · [Generation settings](config.json)

```bash
bash tianyi/models/nail_set_diffuser/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nail_set_diffuser/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.65**, with 76 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model nail_set_diffuser
```
