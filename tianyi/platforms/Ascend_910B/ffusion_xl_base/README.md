# FFusionXL BASE on Ascend 910B

Use the [checkpoint](https://huggingface.co/FFusion/FFusionXL-BASE) with the [A100 settings](../../../models/ffusion_xl_base/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ffusion_xl_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ffusion_xl_base/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ffusion_xl_base
```
