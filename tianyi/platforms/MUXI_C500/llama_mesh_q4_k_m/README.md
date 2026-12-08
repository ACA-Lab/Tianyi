# LLaMA-Mesh Q4_K_M

LLaMA-Mesh is a language model trained to emit 3D meshes as text. This entry
ranks two continuations with the Q4_K_M checkpoint using the same llama.cpp
settings as A100, including a 4,096-token context, batch size 512 and seed 42.
The launcher downloads the public GGUF checkpoint on first use.
[Checkpoint](https://huggingface.co/bartowski/LLaMA-Mesh-GGUF/blob/a8ebec428764f081c6a3ae8c1c30a73cd338a387/LLaMA-Mesh-Q4_K_M.gguf)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/llama_mesh_q4_k_m/run.sh \
  --question 'How can you dry a wet plate?' --solutions 'Use a clean towel.' 'Soak it in water.'
```

PIQA compares the token-normalized likelihood of each answer. The shared
single-card run answered 79 of 100 on C500. Replaying the three original C500
input shards reproduced all archived scores and the original 78 correct answers.
[Evaluation protocol](../../../../evaluation/piqa_token/README.md)

```sh
python3 -m evaluation.piqa_token.evaluate_MUXIC500
```
