# FastGAN Few-Shot Universe on MLU590

This HugGAN checkpoint generates 1024 × 1024 astronomy images from a 256-dimensional noise vector. Inference uses FP32 on MLU590 and seeds both the input vector and the generator layers. [Checkpoint](https://huggingface.co/huggan/fastgan-few-shot-universe/tree/803e4d48ccece45a699d04bed973fdca992e3e40)

```sh
bash tianyi/platforms/MLU_590/fastgan_universe/run.sh --seed 42 --output-dir /outputs/fastgan_universe
```

```sh
python3 evaluation/nasa_universe/evaluate_MLU590.py --model fastgan_universe
```

Clean-FID KID compares 100 generated images with the 45 NASA observations used by the archived run. [Evaluation and image credits](../../../../evaluation/nasa_universe/README.md)
