# Qwen3-8B on MetaX C500

Qwen3-8B is a multilingual language model. The C500 launcher reuses the A100 BF16 continuation scorer with the same tokenizer and 4,096-token context. [Published checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and tokenizer from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/qwen3_8b/run.sh \
  --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

The MMLU harness disables thinking in the checkpoint's chat template and formats the five development examples as successive turns. C500 answered **10,104/14,042** questions correctly and A100 answered **10,111/14,042**. [MMLU evaluation](../../../../evaluation/mmlu/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model qwen3_8b
```
