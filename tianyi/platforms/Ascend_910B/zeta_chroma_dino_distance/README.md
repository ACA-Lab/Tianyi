# Zeta-Chroma Base DINO Distance on Ascend 910B

The [workflow](../../../models/zeta_chroma_dino_distance/workflow.json) uses [Zeta-Chroma](https://huggingface.co/lodestones/Zeta-Chroma) and the [Qwen3-4B text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B). After 50 Euler steps, it maps the three output channels directly to a 1024 × 1024 RGB image.

```bash
bash tianyi/platforms/Ascend_910B/zeta_chroma_dino_distance/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

Mean category accuracy on the first 100 [GenEval prompts](../../../../evaluation/geneval/) was 0.95625.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model zeta_chroma_dino_distance
```
