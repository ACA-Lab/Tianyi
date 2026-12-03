# LLaMA-Mesh Q4_K_M

Run the Q4_K_M language model with llama.cpp’s CUDA multiple-choice backend. The A100 run used a context of 4,096 tokens, batch size 512, 99 GPU layers, four CPU threads and seed 42. [GGUF checkpoint](https://huggingface.co/bartowski/LLaMA-Mesh-GGUF/blob/a8ebec428764f081c6a3ae8c1c30a73cd338a387/LLaMA-Mesh-Q4_K_M.gguf)

```sh
bash tianyi/models/llama_mesh_q4_k_m/run.sh --question 'How can you dry a wet plate?' --solutions 'Use a clean towel.' 'Soak it in water.'
```

The original run answered **78/100** PIQA validation questions correctly using the mean log probability per divergent token. [Full evaluation and scoring](../../../evaluation/piqa_token/README.md)

```sh
python3 evaluation/piqa_token/evaluate.py --model llama_mesh_q4_k_m
```
