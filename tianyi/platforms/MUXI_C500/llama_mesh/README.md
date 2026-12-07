# LLaMA-Mesh

LLaMA-Mesh represents 3D meshes as text. This entry scores a text continuation with the same BF16 checkpoint, tokenizer, and SDPA attention as the A100 entry. [Published weights and tokenizer](https://huggingface.co/Zhengyi/LLaMA-Mesh/tree/8744c58e8cbbaa0be1e9111adf2f4962e5d8ff2c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/llama_mesh/run.sh \
  --prompt $'Question: How can you dry a wet plate?\nAnswer:' \
  --continuation 'Use a clean towel.'
```

The separate PIQA evaluator measures language accuracy across 100 physical commonsense questions. C500 and A100 each answered 77 correctly. [Dataset and evaluation](../../../../evaluation/piqa/README.md)

```sh
python3 -m evaluation.piqa.evaluate_MUXIC500 --model llama_mesh
```
