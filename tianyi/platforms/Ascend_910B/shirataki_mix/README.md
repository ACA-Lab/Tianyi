# ShiratakiMix on Ascend 910B

The runner downloads [ShiratakiMix](https://huggingface.co/Vsukiyaki/ShiratakiMix) and generates a 512 × 512 image with [25 PNDM steps](../../../models/shirataki_mix/config.json) and guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/shirataki_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The score on the first 100 [GenEval prompts](../../../../evaluation/geneval/) was **0.55625**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model shirataki_mix
```
