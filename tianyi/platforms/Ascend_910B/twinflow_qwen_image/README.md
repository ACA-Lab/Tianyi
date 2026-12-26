# TwinFlow Qwen-Image on Ascend 910B

The runner downloads the [TwinFlow weights](https://huggingface.co/inclusionAI/TwinFlow). The seed fixes the initial noise. TwinFlow draws additional noise from the CPU random stream, so repeated runs can differ.

```bash
bash tianyi/platforms/Ascend_910B/twinflow_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model twinflow_qwen_image
```
