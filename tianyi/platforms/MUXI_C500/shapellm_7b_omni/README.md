# ShapeLLM 7B Omni

ShapeLLM is a multimodal model for working with 3D meshes. This entry uses its text capability to score a continuation. C500 and A100 use the same BF16 checkpoint, tokenizer inputs, and SDPA attention. [Published weights and tokenizer](https://huggingface.co/yejunliang23/ShapeLLM-7B-omni/tree/b9922e4feb9bfbffe5f1c9941146b8a8f1fb124e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/shapellm_7b_omni/run.sh \
  --prompt $'Question: How can you dry a wet plate?\nAnswer:' \
  --continuation 'Use a clean towel.'
```

The separate PIQA evaluator measures language accuracy on 100 physical commonsense questions. C500 answered 51 and A100 answered 52 correctly. [Dataset and evaluation](../../../../evaluation/piqa/README.md)

```sh
python3 -m evaluation.piqa.evaluate_MUXIC500 --model shapellm_7b_omni
```
