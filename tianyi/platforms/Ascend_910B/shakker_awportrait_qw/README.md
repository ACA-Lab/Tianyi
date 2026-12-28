# Shakker AWPortrait-QW on Ascend 910B

The runner downloads [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) and the [AWPortrait-QW LoRA](https://huggingface.co/Shakker-Labs/AWPortrait-QW). Evaluation uses the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
bash tianyi/platforms/Ascend_910B/shakker_awportrait_qw/run.sh --prompt 'a portrait in soft window light' --seed 42 --output /outputs/portrait.png
python3 -m evaluation.geneval.evaluate_ascend910b --model shakker_awportrait_qw
```
