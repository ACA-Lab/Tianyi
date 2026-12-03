# Lumina-mGPT-2.0

Lumina-mGPT-2.0 runs the author’s speculative Jacobi sampler in BF16. The archived A100 run split the 32 transformer layers evenly across two GPUs and decoded with MoVQGAN 270M. Generation uses 768 × 768 images, CFG 4, temperature 1, image top-k 4096 and text top-k 10. [Checkpoint](https://huggingface.co/Alpha-VLLM/Lumina-mGPT-2.0/tree/3d541ea5eceb13365be2412c8e363be2e2cc0bd7) · [Author code](https://github.com/Alpha-VLLM/Lumina-mGPT-2.0/tree/0a54b9e0f1bf4ea3577e8a3b1b27b652fbc1e6cc)

```sh
GPU_ID=0,1 bash tianyi/models/lumina_mgpt_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M000114-t2i-101` accepted 76/80 single-object and 13/20 two-object images for a GenEval100 score of **0.8**. The inference runtime uses PyTorch 2.6 with CUDA 12.4 and Transformers 4.46.2. [Evaluation](../../../evaluation/geneval/README.md)

```sh
GPU_ID=0,1 python3 evaluation/geneval/evaluate.py --model lumina_mgpt_2
```
