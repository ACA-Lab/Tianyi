# Gemma 3 12B IT QAT (Unquantized)

The A100 run used the unquantized BF16 checkpoint and its Gemma 3 chat template, with a 4,096-token context. Five independent A100 workers scored disjoint subject groups with batch size one. By default the evaluation maps the five groups to devices 0–4. Set `GPU_ID` to five comma-separated device IDs to change the mapping. Accept the Gemma terms and supply an authorized `HF_TOKEN` for the gated checkpoint. [Model and tokenizer](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized/tree/68f7ee4fbd59087436ada77ed2d62f373fdd4482)

```sh
bash tianyi/models/gemma_3_12b_it_qat/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

On five-shot MMLU the model answered **10,191 of 14,042** questions correctly (accuracy **0.725751**). [Dataset and scoring](../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate.py --model gemma_3_12b_it_qat
```
