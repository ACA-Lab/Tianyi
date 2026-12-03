# lllyasviel FLUX.1 Dev Q4_K_S Mirror

This repository mirrors the City96 Q4_K_S transformer. The two repositories publish identical checkpoint bytes. Generate images on one A100 with the ComfyUI-GGUF loader. This run used zeroed negative conditioning, 1024 × 1024 pixels, 28 Euler steps, the simple schedule, CFG 1 and FLUX guidance 3.5. [GGUF checkpoint](https://huggingface.co/lllyasviel/FLUX.1-dev-gguf/tree/76defce5950b07bbd3206a7d2a5e5b66c19ba03c) · [Workflow](workflow.json)

```sh
bash tianyi/models/lllyasviel_flux_dev_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lllyasviel_flux_dev_q4_k_s/bench.png
```

GenEval accepted 79/80 single-object and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.94375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model lllyasviel_flux_dev_q4_k_s
```
