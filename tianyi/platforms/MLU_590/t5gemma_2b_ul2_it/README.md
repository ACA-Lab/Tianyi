# T5Gemma 2B-2B UL2 IT on MLU590

This instruction-tuned model uses a 2B encoder and a 2B decoder to score continuations. The port uses BF16, an 8,192-token context and the original chat template. Accept the Gemma license and set an authorized `HF_TOKEN` to download the checkpoint. [Model and tokenizer](https://huggingface.co/google/t5gemma-2b-2b-ul2-it/tree/6a196a58ce2786cd139a1217a85d1f7b9984e330)

## Inference

Run from the repository root with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/t5gemma_2b_ul2_it/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

Five-shot MMLU formats examples as chat turns and scores each answer choice with the encoder-decoder model. The archived MLU590 run answered **8,219 of 14,042** questions correctly (**58.5315%**). [Dataset and scoring](../../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate_MLU590.py --model t5gemma_2b_ul2_it
```
