# Portrait+

The archived A100 run used the released Stable Diffusion components and PNDM scheduler. It generated 512 × 512 images in 50 steps with guidance scale 7.5, an empty negative prompt and a seeded CPU generator. The UNet and CLIP encoder ran in FP16, and the VAE decoded in FP32. [Model release](https://huggingface.co/wavymulder/portraitplus/tree/edc3dc5233916dd716d1413dc2f8d427cb4f3e69) · [Generation settings](config.json)

```bash
bash tianyi/models/portrait_plus/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/portrait_plus/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.55**, with 76 of 80 single-object prompts and 3 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model portrait_plus
```
