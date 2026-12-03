# Z-Image-Turbo SDA

The adapter supplies two full LoKr factors per parameter. Form each Kronecker product in FP32, cast it to the base weight dtype and add it at scale 1. All 240 target tensors were matched. The pipeline uses model CPU offload on one A100. The archived run used 512 × 512 images, 8 steps, guidance 0 and a CPU generator. [Adapter](https://huggingface.co/F16/z-image-turbo-sda/tree/41a61f7c06155a681a04a1c8f775243393ed64d8) · [Base](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · [Configuration](config.json)

```sh
bash tianyi/models/z_image_turbo_sda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_sda/bench.png
```

GenEval accepted 80/80 single-object images and 14/20 two-object images. Mean category accuracy was **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_turbo_sda
```
