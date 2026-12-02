# SDXL Flash

Generate a prompt on one A100.

```sh
bash tianyi/models/sdxl_flash/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_flash/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used DPMSolverSinglestepScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/sd-community/sdxl-flash/tree/e34c99ffd7d7e8da501fef94e7119f65dd8ee542) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_flash
```

The archived detector recorded 80/80 for single objects and 12/20 for two objects. The mean category accuracy is **0.8**. [GenEval protocol](../../../evaluation/geneval/README.md)
