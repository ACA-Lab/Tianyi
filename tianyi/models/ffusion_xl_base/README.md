# FFusionXL BASE

Generate an image on one A100.

```sh
bash tianyi/models/ffusion_xl_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ffusion_xl_base/bench.png
```

The archived run loaded the model in FP16. It generated 768 × 768 images with 20 steps, guidance 7, a CUDA generator and Euler ancestral discrete sampling. [Published checkpoint](https://huggingface.co/FFusion/FFusionXL-BASE/tree/bef1f5e1dc758a3c0d2a4191b7646ef015a9284e) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model ffusion_xl_base
```

The archived detector marked 79/80 single-object and 16/20 two-object images correct. The mean category accuracy is **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)
