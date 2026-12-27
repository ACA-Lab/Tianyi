# SDXL Flash on Ascend 910B

The runner downloads [SDXL Flash](https://huggingface.co/sd-community/sdxl-flash) and uses the A100 benchmark settings of 50 DPM-Solver steps at 512×512.

```bash
tianyi/platforms/Ascend_910B/sdxl_flash/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sdxl_flash
```
