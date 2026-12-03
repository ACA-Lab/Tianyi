# Obama portrait DDPM

Generate 128 × 128 portraits on one A100 with the author’s DDPM weights and 150 denoising steps. [Model](https://huggingface.co/nroggendorff/obama)

```sh
GPU_ID=0 bash tianyi/models/obama_ddpm/run.sh --seed 42 --output-dir /outputs/obama_ddpm
```

The archived run reports exploratory KID **0.1942650483230064** and FID **248.77202981670428** on 53 generated portraits and 53 curated government-photo crops. [Evaluation](../../../evaluation/obama_portraits/README.md)
