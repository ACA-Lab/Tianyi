# Raena Qwen-Image

Apply the named adapter at scale 1 over Qwen-Image. The archived run generated 512 × 512 images at 20 steps and true CFG 4 with a CPU generator. It used sequential CPU offload on one A100. [Model](https://huggingface.co/Raelina/Raena-Qwen-Image/tree/77225b21fcf208d88ab47254361c754947d7c637) · [Configuration](config.json)

```sh
bash tianyi/models/raena_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/raena_qwen_image/bench.png
```

GenEval accepted 79/80 single-object images and 19/20 two-object images across 100 prompts. Mean category accuracy was **0.96875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model raena_qwen_image
```
