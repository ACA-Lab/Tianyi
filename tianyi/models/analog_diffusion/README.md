# Analog Diffusion

The archived A100 run used the released Stable Diffusion components and PNDM scheduler. It generated 512 × 512 images in 50 steps with guidance scale 7.5, an empty negative prompt and a seeded CPU generator. The UNet, CLIP encoder and VAE ran in FP16. [Model release](https://huggingface.co/wavymulder/Analog-Diffusion/tree/211449c273875dedc683fdb5a95d8a0ff9d76484) · [Generation settings](config.json)

```bash
bash tianyi/models/analog_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/analog_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6125**, with 74 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model analog_diffusion
```
