# HiDream-I1 Fast Q4_K_M

Generate 1024 × 1024 images on one A100 with the city96 Q4_K_M transformer, four GGUF text encoders and the GGUF VAE. The HiDream text encoder uses the Llama vocabulary size of 128,320. The archived ComfyUI workflow used 16 euler steps, the simple schedule, shift 3 and CFG 1. [Checkpoint](https://huggingface.co/city96/HiDream-I1-Fast-gguf/tree/35b44ecb8a958abfa3f6b17f28d8a094f133eb57) · [Workflow](workflow.json)

```sh
bash tianyi/models/hidream_i1_fast_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_i1_fast_q4_k_m/bench.png
```

GenEval accepted 80/80 single-object images and 19/20 two-object images across 100 prompts. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model hidream_i1_fast_q4_k_m
```
