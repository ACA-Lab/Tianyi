# Z-Image-Turbo DeJPEG Detailed

Use the detailed DeJPEG LoRA at scale 1 with the BF16 Z-Image-Turbo pipeline. Its missing alpha values are set to their down-projection ranks. The archived run used model CPU offload on one A100, 512 × 512 images, 8 steps, guidance 0 and a CPU generator. [Model](https://huggingface.co/wcde/Z-Image-Turbo-DeJPEG-Lora/tree/a963b554171a35895660af26fe9e931994fb9587) · [Configuration](config.json)

```sh
bash tianyi/models/z_image_turbo_dejpeg/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_dejpeg/bench.png
```

GenEval accepted 80/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_turbo_dejpeg
```
