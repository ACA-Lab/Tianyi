# RomixERR Pornmaster v1 Z-Image-Turbo

Load checkpoint `Pornmaster_v1_000044700.safetensors` on Z-Image-Turbo. The archived loader sets each missing LoRA alpha to its down-projection rank and uses scale 1. Sampling uses BF16, model CPU offload, a CPU generator, 512 × 512 pixels, 16 steps and CFG 0. The GenEval prompts were used verbatim. [Adapter](https://huggingface.co/RomixERR/Pornmaster_v1-Z-Images-Turbo/tree/2da2579a717ecb4059963421b4f974a719f3cd64) · [Configuration](config.json)

```sh
bash tianyi/models/romixerr_z_image_turbo_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/romixerr_z_image_turbo_lora/bench.png
```

GenEval accepted 79/80 single-object images and 15/20 two-object images. Mean category accuracy was **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model romixerr_z_image_turbo_lora
```
