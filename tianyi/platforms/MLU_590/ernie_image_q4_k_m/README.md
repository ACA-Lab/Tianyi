# ERNIE-Image Q4_K_M on MLU590

[ERNIE-Image Q4_K_M](https://huggingface.co/unsloth/ERNIE-Image-GGUF/tree/7b6dfaae7389b463d7fb4669e33c560d36ad108c) is a quantized text-to-image model. Its prompt enhancer expands the caption with seed 0. The image seed is separate. The [A100 workflow](../../../models/ernie_image_q4_k_m/workflow.json) uses 50 Euler steps, the simple schedule and CFG 4 at 1024 × 1024.

Run this once on an A100 with PyTorch 2.6.0+cu124. Both hosts need the same `$HF_HOME/tianyi/a100-ernie` directory. The tables contain math functions and rotary embeddings for the prompt enhancer.

```sh
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
```

## Inference

The runner downloads the GGUF, text encoder, prompt enhancer and VAE from Hugging Face. One MLU590 runs the models. The CPU handles stable token ordering and part of the BF16 attention calculation.

```sh
bash tianyi/platforms/MLU_590/ernie_image_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie_image_q4_k_m/bench.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and scores the generated images on CPU. MLU590 passed 77 of 80 single-object prompts and 17 of 20 two-object prompts. Mean category accuracy was **0.90625** on MLU590 and **0.89375** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ernie_image_q4_k_m
```
