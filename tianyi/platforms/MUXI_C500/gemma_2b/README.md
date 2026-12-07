# Gemma 2B on MetaX C500

Gemma 2B is a pretrained language model. The C500 launcher reuses the A100 continuation scorer with the same BF16 weights, fast tokenizer, and 8,192-token context. [Published checkpoint](https://huggingface.co/google/gemma-2b/tree/9cf48e52b224239de00d483ec8eb84fb8d0f3a3a)

## Inference

Build the shared C500 image and select a render node. Request access to the checkpoint on Hugging Face and set `HF_TOKEN` to a token with read access. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/gemma_2b/run.sh \
  --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

The evaluator gives the base model five examples as plain text and scores the four answer choices. C500 answered **5,762/14,042** questions correctly and A100 answered **5,759/14,042**. [MMLU evaluation](../../../../evaluation/mmlu/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model gemma_2b
```
