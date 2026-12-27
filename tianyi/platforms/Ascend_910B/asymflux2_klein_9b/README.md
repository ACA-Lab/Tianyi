# AsymFLUX.2 Klein 9B on Ascend 910B

The runner downloads [Klein Base 9B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B) and the [AsymFLUX adapter](https://huggingface.co/Lakonik/AsymFLUX.2-klein-9B). It generates a 960 × 1280 image in 38 steps.

```bash
bash tianyi/platforms/Ascend_910B/asymflux2_klein_9b/run.sh --prompt 'A red scarf on a wooden chair' --seed 42 --output /outputs/scarf.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model asymflux2_klein_9b
```
