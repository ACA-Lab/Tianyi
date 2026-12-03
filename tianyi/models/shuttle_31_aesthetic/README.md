# Shuttle 3.1 Aesthetic

The archived run used the complete BF16 Diffusers pipeline with model CPU offload on one A100. It generated 1024 × 1024 images at 4 steps and guidance 3.5 with a CPU generator and a 256-token T5 limit. [Model](https://huggingface.co/shuttleai/shuttle-3.1-aesthetic/tree/6e1883042a221853a4b8a89cd6b563bcfe784741) · [Configuration](config.json)

```sh
bash tianyi/models/shuttle_31_aesthetic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shuttle_31_aesthetic/bench.png
```

GenEval accepted 78/80 single-object images and 12/20 two-object images across 100 prompts. Mean category accuracy was **0.7875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shuttle_31_aesthetic
```
