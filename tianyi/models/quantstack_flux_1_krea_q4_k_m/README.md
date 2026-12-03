# FLUX.1 Krea-dev Q4_K_M

Generate a 1024 × 1024 image with QuantStack’s Q4_K_M checkpoint, CLIP-L, FP16 T5-XXL and the original FLUX.1 VAE. The ComfyUI workflow uses 28 Euler steps, the simple scheduler, FLUX guidance 3.5 and CFG 1. Accept the FLUX.1-dev license and set `HF_TOKEN` for the VAE. [Quantized checkpoint](https://huggingface.co/QuantStack/FLUX.1-Krea-dev-GGUF/tree/b17b5df266ee23dcdea70e027173002aac36a1c8) · [VAE](https://huggingface.co/black-forest-labs/FLUX.1-dev) · [Workflow](workflow.json)

```sh
bash tianyi/models/quantstack_flux_1_krea_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/quantstack_flux_1_krea_q4_k_m/bench.png
```

One A100 generated the 100 GenEval images. The archived loader checked all 780 denoiser tensors against the selected GGUF file. The official evaluator accepted 80/80 single-object and 17/20 two-object images, giving a mean category accuracy of **0.925** for Q4_K_M. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model quantstack_flux_1_krea_q4_k_m
```
