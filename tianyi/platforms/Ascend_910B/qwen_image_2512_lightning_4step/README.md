# Qwen-Image-2512 Lightning 4-step on Ascend 910B

The runner downloads the [base model](https://modelscope.cn/models/Qwen/Qwen-Image-2512) and [LoRA weights](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning).

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_2512_lightning_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qwen_image_2512_lightning_4step
```
