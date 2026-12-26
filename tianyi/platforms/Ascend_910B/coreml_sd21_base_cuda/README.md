# Stable Diffusion 2.1 Base (Core ML index) on Ascend 910B

The [ComfyUI workflow](../../../models/coreml_sd21_base_cuda/workflow.json) uses the [EMA checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base) and 50 Euler steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/coreml_sd21_base_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/coreml_sd21_base_cuda/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model coreml_sd21_base_cuda
```
