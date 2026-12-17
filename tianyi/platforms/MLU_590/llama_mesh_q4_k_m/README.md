# LLaMA-Mesh Q4_K_M on MLU590

LLaMA-Mesh represents 3D meshes as text. This example uses the [Q4_K_M checkpoint](https://huggingface.co/bartowski/LLaMA-Mesh-GGUF/blob/a8ebec428764f081c6a3ae8c1c30a73cd338a387/LLaMA-Mesh-Q4_K_M.gguf) to choose between two answers to a physical reasoning question.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the GGUF file. The image builds llama.cpp b4132 with MLU kernels for Q4_K and Q6_K matrix products and FP16 attention. The [input format](../../../models/llama_mesh_q4_k_m/infer.py) and [settings](../../../models/llama_mesh_q4_k_m/config.json) are shared with A100.

```sh
bash tianyi/platforms/MLU_590/llama_mesh_q4_k_m/run.sh \
    --question 'How can you dry a wet plate?' \
    --solutions 'Use a clean towel.' 'Soak it in water.'
```

## PIQA

```sh
python3 evaluation/piqa_token/evaluate_MLU590.py --model llama_mesh_q4_k_m
```

The evaluator downloads [PIQA](https://huggingface.co/datasets/lighteval/piqa) and uses the same 100 validation questions as A100. It compares the mean token log probabilities after the two answers diverge. Both platforms answered 78 questions correctly.

See `outputs/llama_mesh_q4_k_m/piqa_token-mlu590/` for predictions and accuracy.
