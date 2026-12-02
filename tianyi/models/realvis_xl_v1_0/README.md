# RealVisXL V1.0

Generate an image on one A100.

```sh
bash tianyi/models/realvis_xl_v1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/realvis_xl_v1_0/bench.png
```

The FP16 model used DPM-Solver SDE with Karras sigmas, 30 steps and guidance 7.5 at 1024 × 1024. The per-prompt seed controls the initial latent. The archived scheduler sampled the Brownian noise seed from the global PyTorch RNG, so repeated runs can produce different images. [Published checkpoint](https://huggingface.co/SG161222/RealVisXL_V1.0/tree/9e0032b3fe49c69cad0c44068f44962436d0f5ed) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model realvis_xl_v1_0
```

The archived run distributed independent prompts across eight A100s. The detector marked 80/80 single-object and 13/20 two-object images correct. The mean category accuracy is **0.825**. [GenEval protocol](../../../evaluation/geneval/README.md)
