# Segmind Vega

Generate a prompt on one A100.

```sh
bash tianyi/models/segmind_vega/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/segmind_vega/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/segmind/Segmind-Vega/tree/7714c4363e5856ff974a4f4b068e8691f26d0b40) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model segmind_vega
```

The archived detector recorded 77/80 for single objects and 5/20 for two objects. The mean category accuracy is **0.60625**. [GenEval protocol](../../../evaluation/geneval/README.md)
