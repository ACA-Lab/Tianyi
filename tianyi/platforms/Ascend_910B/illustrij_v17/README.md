# Illustrij v17 on Ascend 910B

The [workflow](../../../models/illustrij_v17/workflow.json) uses 20 Euler steps at 768 × 768. The runner downloads the [checkpoint](https://huggingface.co/Tenofas/ComfyUI/tree/1df93950728143f9c270441e827869c1a6765eb5/checkpoints) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/illustrij_v17/run.sh --prompt 'a watercolor painting of a sailboat' --seed 42 --output /outputs/illustrij_v17/boat.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model illustrij_v17
```
