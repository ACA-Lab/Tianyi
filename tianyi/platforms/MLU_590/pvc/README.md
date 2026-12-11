# PVC v2 on MLU590

PVC v2 is a Waifu Diffusion fine-tune trained on PVC figurine images. The launcher downloads the [author's Diffusers checkpoint](https://huggingface.co/p1atdev/pvc/tree/4b8b034003f1bce987c1865e3010bf6eefcf7d1a). The recorded A100 and MLU590 runs use FP16, 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU generator.

```sh
bash tianyi/platforms/MLU_590/pvc/run.sh --prompt 'An anime figurine wearing a blue cape' --seed 42 --output /outputs/pvc.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pvc
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and scores them on CPU.
