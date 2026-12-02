# Openjourney

The archived A100 run used the released Stable Diffusion components and PNDM scheduler. It generated 512 × 512 images in 50 steps with guidance scale 7.5, an empty negative prompt and a CUDA generator. The UNet, CLIP encoder and VAE ran in FP16. The full pipeline first loaded the released weights in FP32 and then converted them to FP16, including the original safety checker. [Model release](https://huggingface.co/prompthero/openjourney/tree/f4572661b028c732b2b97c8fbdc32fa5db3afe03) · [Generation settings](config.json)

```bash
bash tianyi/models/openjourney/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openjourney/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.61875**, with 79 of 80 single-object prompts and 5 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model openjourney
```
