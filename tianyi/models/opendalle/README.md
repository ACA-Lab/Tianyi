# OpenDalle

Generate a prompt on one A100.

```sh
bash tianyi/models/opendalle/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/opendalle/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/dataautogpt3/OpenDalle/tree/903212637ebf961e35f1bd85e7716d85e8212fa6) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model opendalle
```

The archived detector recorded 80/80 for single objects and 12/20 for two objects. The mean category accuracy is **0.8**. [GenEval protocol](../../../evaluation/geneval/README.md)
