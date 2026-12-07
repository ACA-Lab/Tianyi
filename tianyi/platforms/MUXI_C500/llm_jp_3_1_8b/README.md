# LLM-jp 3 1.8B on MetaX C500

LLM-jp 3 1.8B is a pretrained language model for Japanese and English. C500 reuses the A100 continuation scorer with the same BF16 weights, fast tokenizer, and 4,096-token context. [Published checkpoint](https://huggingface.co/llm-jp/llm-jp-3-1.8b/tree/60acda32e07c72b82ce5a73d60b21b3d65e0c810)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/llm_jp_3_1_8b/run.sh \
  --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

The evaluator gives the base model five development examples as plain text and scores the four answer choices. C500 answered **3,445/14,042** questions correctly and A100 answered **3,474/14,042**. [MMLU evaluation](../../../../evaluation/mmlu/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model llm_jp_3_1_8b
```
