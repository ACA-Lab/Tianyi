# Pixel Art Style LoRA for Z-Image-Turbo

Load the named LoRA at scale 1 on the BF16 Z-Image-Turbo base using model CPU offload. The archived loader sets each missing LoRA alpha to its down-projection rank. The benchmark used 512 × 512 images, 8 steps, guidance 0 and a CPU generator. [Model](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo/tree/0a5092d1619664d94a5a36784f92db84b3ae62bd) · [Configuration](config.json)

```sh
bash tianyi/models/pixel_art_z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixel_art_z_image_turbo/bench.png
```

GenEval accepted 80/80 single-object images and 15/20 two-object images. Mean category accuracy was **0.875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model pixel_art_z_image_turbo
```
