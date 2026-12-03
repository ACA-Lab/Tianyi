# Ideogram 4 Q4_0

Generate 1024 × 1024 images with the conditional and unconditional Q4_0 models, Qwen3-VL-8B-Instruct Q4_K_M and the FLUX.2-dev VAE. The CUDA build of stable-diffusion.cpp runs on one A100 with flash attention and CPU offloading. The launcher sends 20 Euler steps and the seed to the native image API. Set `HF_TOKEN` after accepting the gated VAE’s terms. [Model](https://huggingface.co/leejet/ideogram-4-GGUF/tree/c93c0ac616d3abc7910c9af0bf117244ce3a11c4) · [Native server](https://github.com/leejet/stable-diffusion.cpp/tree/3f8527a46c54ecf4cb4ed6003da8e8982283c73c) · [VAE](https://huggingface.co/black-forest-labs/FLUX.2-dev)

```sh
bash tianyi/models/ideogram_4_q4_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ideogram_4_q4_0/bench.png
```

GenEval evaluated all 100 outputs. The detector accepted 5/80 single-object and 0/20 two-object images, giving a mean category accuracy of **0.03125**. The historical run used GenEval’s plain captions. The upstream model card also shows a structured prompt format for standalone use. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ideogram_4_q4_0
```
