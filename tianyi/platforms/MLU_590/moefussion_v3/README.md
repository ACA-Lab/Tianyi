# moeFussion v3.0.0 on MLU590

[moeFussion v3.0.0](https://huggingface.co/LoliRimuru/moeFussion/tree/dc6ff2298aeeb56ac7318eb3fde126b7e72428c8) generates anime-style images from text. The launcher uses the uncond-0-fm checkpoint and the [same ComfyUI workflow as A100](../../../models/moefussion_v3/workflow.json).

## Inference

Generate an 832 × 1144 image with 30 ER-SDE steps, the simple schedule and guidance 4. The workflow supplies the negative prompt.

```bash
bash tianyi/platforms/MLU_590/moefussion_v3/run.sh \
    --prompt 'an anime drawing of a city at dusk' --seed 42 --output /outputs/moefussion_v3/sample.png
```

## GenEval

The evaluator uses the first 100 prompts and seeds 42–141. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.85000** on MLU590 and **0.88750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model moefussion_v3
```
