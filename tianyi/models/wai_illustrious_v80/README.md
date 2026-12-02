# WAI Illustrious v8.0

Generate a prompt on one A100.

```sh
bash tianyi/models/wai_illustrious_v80/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wai_illustrious_v80/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/John6666/wai-nsfw-illustrious-v80-sdxl/tree/925cea128f774baa7fb31cbec79f043be15b18b4) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model wai_illustrious_v80
```

The archived detector recorded 69/80 for single objects and 7/20 for two objects. The mean category accuracy is **0.60625**. [GenEval protocol](../../../evaluation/geneval/README.md)
