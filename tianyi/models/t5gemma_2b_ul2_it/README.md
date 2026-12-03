# T5Gemma 2B-2B UL2 IT

This instruction-tuned T5Gemma has a 2B encoder and a 2B decoder. The recorded run scored answer choices in BF16 on one A100 with batch size four, an 8,192-token context and the checkpoint’s multi-turn chat template. Accept the Gemma terms and supply an authorized `HF_TOKEN` for the gated checkpoint. [Model and tokenizer](https://huggingface.co/google/t5gemma-2b-2b-ul2-it/tree/6a196a58ce2786cd139a1217a85d1f7b9984e330)

```sh
bash tianyi/models/t5gemma_2b_ul2_it/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

On five-shot MMLU the model answered **8,216 of 14,042** questions correctly (accuracy **0.585102**). [Dataset and scoring](../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate.py --model t5gemma_2b_ul2_it
```
