# Llama 3.2 1B Instruct on MetaX C500

Llama 3.2 1B Instruct is an instruction-tuned language model. C500 reuses the A100 continuation scorer with the same BF16 checkpoint, tokenizer, and 4,096-token context. The C500 launcher selects eager attention. [Published checkpoint](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/tree/9213176726f574b556790deb65791e0c5aa438b6)

## Inference

Build the shared C500 image and select a render node. Request access to the gated checkpoint on Hugging Face and set `HF_TOKEN` to a token with read access. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/llama_3_2_1b_instruct/run.sh \
  --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

The evaluator uses the checkpoint's chat template and the same five development examples per subject on both platforms, with the template date fixed to the archived run. C500 answered **6,468/14,042** questions correctly and A100 answered **6,485/14,042**. [MMLU evaluation](../../../../evaluation/mmlu/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model llama_3_2_1b_instruct
```
