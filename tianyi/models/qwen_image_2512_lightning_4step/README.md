# Qwen-Image-2512 Lightning 4-step

Apply the BF16 4-step Lightning adapter to Qwen-Image-2512 at weight 1. The archived run used 1328 × 1328 pixels, the author’s dynamic Euler schedule with both shifts set to ln(3), and true CFG 1. Sequential CPU offload kept the BF16 components within one A100. The Chinese negative prompt and CPU seed are recorded in the configuration. [Model](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning/tree/a52649c9d0f6e1a248bff13f0df33bb8a2abdb52) · [Configuration](config.json)

```sh
bash tianyi/models/qwen_image_2512_lightning_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_2512_lightning_4step/bench.png
```

GenEval accepted 80/80 single-object images and 20/20 two-object images across 100 prompts. Mean category accuracy was **1**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_2512_lightning_4step
```
