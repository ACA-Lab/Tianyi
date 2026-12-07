# Gemma 3 12B IT QAT on MetaX C500

Gemma 3 is an instruction-tuned language model. The inference command scores a continuation using the published unquantized QAT checkpoint in BF16. Accept the Gemma terms and set `HF_TOKEN` before the first run. [Hugging Face checkpoint](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized/tree/68f7ee4fbd59087436ada77ed2d62f373fdd4482)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/gemma_3_12b_it_qat/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

The five-shot MMLU evaluator uses the same chat template, 4,096-token context, BF16 and batch size of one on both platforms. The archived scores were 10,188 correct answers on C500 and 10,191 on A100 out of 14,042. [Dataset and evaluation](../../../../evaluation/mmlu/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model gemma_3_12b_it_qat
```
