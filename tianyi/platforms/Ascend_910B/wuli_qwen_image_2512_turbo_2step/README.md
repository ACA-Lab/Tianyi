# Wuli Qwen-Image-2512 Turbo 2-step on Ascend 910B

The runner downloads the [base model](https://modelscope.cn/models/Qwen/Qwen-Image-2512) and [LoRA weights](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA-2-Steps).

```bash
bash tianyi/platforms/Ascend_910B/wuli_qwen_image_2512_turbo_2step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model wuli_qwen_image_2512_turbo_2step
```
