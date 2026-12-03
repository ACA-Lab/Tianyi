# HugGAN FastGAN Few-Shot Shells

Generate 1024 × 1024 seashell images on one A100. The pinned public revision supplies the same generator code and checkpoint bytes as the archived run. [Model](https://huggingface.co/huggan/fastgan-few-shot-shells/tree/698843e8a0c88fb7384898ca5f09f82b55b26a93)

```sh
bash tianyi/models/fastgan_shells/run.sh --seed 42 --output-dir /outputs/shells
```

```sh
python3 evaluation/seashell_kid/evaluate.py
```

The benchmark compares 100 generated images with 12 credited iNaturalist photographs using Clean-FID InceptionV3 features and the full-sample polynomial KID estimator. The archived KID was **0.10551139**. The small reference set includes natural and textured backgrounds, so the score reflects differences in background as well as the shells. [Reference photographs and credits](../../../evaluation/seashell_kid/images.jsonl)
