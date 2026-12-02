# Vox2

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/plasmo/vox2/tree/951a9c4a18dbb61728629bcd7e901e9ac5d0152d) · [Generation settings](config.json)

```bash
bash tianyi/models/vox2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/vox2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6375**, with 78 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model vox2
```
