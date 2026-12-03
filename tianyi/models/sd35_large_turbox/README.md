# TensorArt SD3.5 Large TurboX

Load the publisher’s complete FP16 Stable Diffusion 3.5 pipeline. The archived run used model CPU offload and VAE tiling on one A100. The archived run used 768 × 1024 images, 8 steps, guidance 1.5 and a CUDA generator. [Model](https://huggingface.co/tensorart/stable-diffusion-3.5-large-TurboX/tree/23edf37b1f32734c2a2fdb4374b35bf9c76a063c) · [Configuration](config.json)

```sh
bash tianyi/models/sd35_large_turbox/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_large_turbox/bench.png
```

GenEval accepted 80/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.925**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sd35_large_turbox
```
