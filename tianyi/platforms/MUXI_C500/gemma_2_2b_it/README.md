# Gemma 2 2B IT on MetaX C500

Gemma 2 2B IT is an instruction-tuned language model. The C500 entry point scores the log-likelihood of a continuation with the same BF16 model, fast tokenizer, and 8,192-token context used on A100. [Published checkpoint](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)

## Inference

Build the shared C500 image and select a render node. The pinned weights and tokenizer download from Hugging Face on the first run. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/gemma_2_2b_it/run.sh \
  --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

The MMLU harness formats the five development examples as successive user and assistant turns with the checkpoint's chat template. C500 answered **8,081/14,042** questions correctly and A100 answered **8,090/14,042**. [MMLU evaluation](../../../../evaluation/mmlu/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model gemma_2_2b_it
```
