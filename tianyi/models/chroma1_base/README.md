# Chroma1 Base

The FP16 transformer and tiled VAE run on the first A100 and the T5 encoder runs on the second. The archived run generated 512 × 512 images in 50 steps with guidance 7.5, FlowMatch Euler shift 1 and a CPU generator. [Published weights](https://huggingface.co/lodestones/Chroma1-Base/tree/50ebe125b67794f4ed8e4985d26a4414ca62aed3) · [Sampling settings](config.json)

```sh
bash tianyi/models/chroma1_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chroma1_base/bench.png
```

GenEval accepted 45/80 single-object and 8/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.48125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model chroma1_base
```
