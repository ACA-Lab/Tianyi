# Wuli Qwen-Image-2512 Turbo 4-step

Apply the BF16 4-step adapter to Qwen-Image-2512 at scale 1. The benchmark generated 1328 × 1328 images with true CFG 1, the base model’s FlowMatch Euler scheduler, a CPU generator and sequential CPU offload on one A100. [Adapter](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA/tree/5f56f05d8c57093e1f2d27826bc9a6c8b16869f7) · [Configuration](config.json)

```sh
bash tianyi/models/wuli_qwen_image_2512_turbo_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wuli_qwen_image_2512_turbo_4step/bench.png
```

GenEval accepted 80/80 single-object images and 20/20 two-object images across 100 prompts. Mean category accuracy was **1**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model wuli_qwen_image_2512_turbo_4step
```
