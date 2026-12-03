# Nunchaku Z-Image-Turbo INT4 R128

Load the quantized R128 transformer with Z-Image-Turbo’s BF16 text encoder and VAE directly on one A100. The archived run used 768 × 768 images, 8 steps, guidance 0 and a CUDA generator. [Transformer](https://huggingface.co/nunchaku-ai/nunchaku-z-image-turbo/tree/ca6bac69c3b0b2bdd31ca5196bf87c5f2a9eaedf) · [Base](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · [Configuration](config.json)

```sh
bash tianyi/models/nunchaku_z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nunchaku_z_image_turbo/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model nunchaku_z_image_turbo
```
