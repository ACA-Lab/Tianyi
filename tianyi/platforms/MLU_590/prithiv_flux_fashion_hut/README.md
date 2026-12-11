# FLUX Fashion Hut Modeling LoRA on MLU590

Fashion Hut is a FLUX.1-dev LoRA for fashion photography. It generates 1024 × 1024 images in 28 steps with guidance 3.5. The transformer and text encoders run in FP16, and the VAE decodes in FP32. The launcher downloads the pinned base and [author adapter](https://huggingface.co/prithivMLmods/Fashion-Hut-Modeling-LoRA/tree/aa3c23596006efbbf298e6ba12f650eee2a46347).

```sh
bash tianyi/platforms/MLU_590/prithiv_flux_fashion_hut/run.sh --prompt 'A model wearing a tailored coat in a studio' --seed 42 --output /outputs/fashion_hut.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_fashion_hut
```

The shared [GenEval runner](../../../../evaluation/geneval/README.md) generates 100 images and scores them on CPU.
