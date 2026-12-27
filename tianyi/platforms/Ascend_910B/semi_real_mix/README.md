# SemiRealMix on Ascend 910B

The runner downloads [SemiRealMix](https://huggingface.co/robotjung/SemiRealMix) and uses the [A100 settings](../../../models/semi_real_mix/config.json) for 50 PNDM steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/semi_real_mix/run.sh --prompt 'A red bicycle by a stone wall' --seed 42 --output /outputs/bicycle.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored 0.71875 on 910B and 0.7125 on A100.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model semi_real_mix
```
