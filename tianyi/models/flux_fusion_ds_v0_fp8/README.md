# FLUX Fusion DS v0 FP8

The all-in-one checkpoint supplies the transformer, both text encoders and the VAE. The FLUX.1-dev repository supplies the configuration and tokenizers. The transformer has no guidance embedding. The archived run used one A100 with FP16 inference and FP32 VAE decoding. Sampling used 1024 × 1024 pixels, 28 steps, guidance 3.5 and a CPU generator. [Checkpoint](https://huggingface.co/Anibaaal/Flux-Fusion-DS-merge-gguf-nf4-fp4-fp8-fp16/tree/94fdba188396c46afd25e0ea8eb803f7b4b9fb4d) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_fusion_ds_v0_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_fusion_ds_v0_fp8/bench.png
```

GenEval accepted 77/80 single-object and 15/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.85625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_fusion_ds_v0_fp8
```
