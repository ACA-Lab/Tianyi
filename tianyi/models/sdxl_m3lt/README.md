# SDXL M3LT

Apply `pytorch_lora_weights.safetensors` to SDXL 1.0 at weight 1. The archived run used one A100, an FP16 pipeline, a CUDA generator and the base Euler scheduler. It generated 512 × 512 images in 20 steps with guidance 5. Its negative prompt was `bad, messy, ugly`. [Adapter](https://huggingface.co/alvdansen/m3lt/tree/7e663b1cb680501c40a6280e02a996183df38816) · [Configuration](config.json)

```sh
bash tianyi/models/sdxl_m3lt/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_m3lt/bench.png
```

GenEval accepted 13/80 single-object images and 0/20 two-object images across 100 prompts. Mean category accuracy was **0.08125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_m3lt
```
