# CommonCanvas XL-C

Generate a prompt on one A100.

```sh
bash tianyi/models/common_canvas_xl_c/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/common_canvas_xl_c/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 25 steps, guidance 7 and a CUDA random generator at 768 × 768. [Published checkpoint](https://huggingface.co/common-canvas/CommonCanvas-XL-C/tree/6e5753ae3eebce4c841f5d49c060212cd03140ed) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model common_canvas_xl_c
```

The archived detector recorded 74/80 for single objects and 11/20 for two objects. The mean category accuracy is **0.7375**. [GenEval protocol](../../../evaluation/geneval/README.md)
