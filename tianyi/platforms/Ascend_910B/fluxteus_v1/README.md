# Fluxteus v1 on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/dataautogpt3/FluxteusV1) and follows the [ComfyUI workflow](../../../models/fluxteus_v1/workflow.json) for 50 Euler steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/fluxteus_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fluxteus_v1/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fluxteus_v1
```
