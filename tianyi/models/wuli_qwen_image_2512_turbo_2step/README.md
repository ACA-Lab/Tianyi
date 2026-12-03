# Wuli Qwen-Image-2512 Turbo 2-step

Apply the BF16 2-step adapter to Qwen-Image-2512 at scale 1. The benchmark generated 1328 × 1328 images with true CFG 1, the base model’s FlowMatch Euler scheduler, a CPU generator and sequential CPU offload on one A100. [Adapter](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA-2-Steps/tree/85afdc701a730b8866d9aa7c7a2eb5bf019b8c00) · [Configuration](config.json)

```sh
bash tianyi/models/wuli_qwen_image_2512_turbo_2step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wuli_qwen_image_2512_turbo_2step/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images across 100 prompts. Mean category accuracy was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model wuli_qwen_image_2512_turbo_2step
```
