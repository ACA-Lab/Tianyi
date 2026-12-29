# FantasyMix on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/theintuitiveye/FantasyMix/tree/d6b1f1670cd8d1bda00f0c4d4cabfa38bf9ae609) and [A100 settings](../../../models/fantasy_mix/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fantasy_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.675**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fantasy_mix
```
