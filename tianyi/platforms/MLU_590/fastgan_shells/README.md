# FastGAN Seashells on MLU590

This HugGAN checkpoint generates 1024 × 1024 seashell images from a 256-dimensional noise vector. Inference uses FP32 and the qualified noise sequence for the initial vector and eight generator layers. [Checkpoint](https://huggingface.co/huggan/fastgan-few-shot-shells/tree/698843e8a0c88fb7384898ca5f09f82b55b26a93)

```sh
bash tianyi/platforms/MLU_590/fastgan_shells/run.sh --seed 42 --output-dir /outputs/fastgan_shells
```

```sh
python3 evaluation/seashell_kid/evaluate_MLU590.py --model fastgan_shells
```

The evaluation computes exploratory polynomial KID on 100 generated images and the 12 archived iNaturalist photographs.
