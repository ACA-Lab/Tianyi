# Kivotos XL 2.0

Generate a prompt on one A100.

```sh
bash tianyi/models/kivotos_xl_2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kivotos_xl_2_0/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerAncestralDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/ckpt/kivotos-xl-2.0/tree/2ed029eaf395aea28c05b1217ef24b9bd7e346ed) · [Sampling parameters](config.json)

The archived checkpoint was published as `yodayo-ai/kivotos-xl-2.0` at revision `b2ea1b45c1f10d5e40f497accf8b484b0a7e0c93`. Since that URL no longer serves the snapshot anonymously, the configuration uses a public mirror. All 18 inference files matched the archived SHA-256 digests. [Mirror and model license](https://huggingface.co/ckpt/kivotos-xl-2.0/blob/2ed029eaf395aea28c05b1217ef24b9bd7e346ed/README.md)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model kivotos_xl_2_0
```

The archived detector recorded 72/80 for single objects and 9/20 for two objects. The mean category accuracy is **0.675**. [GenEval protocol](../../../evaluation/geneval/README.md)
