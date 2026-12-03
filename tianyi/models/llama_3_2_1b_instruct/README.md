# Llama 3.2 1B Instruct

The model requires access through its Hugging Face license. Score a continuation on one A100. The archived harness used BF16, a fast tokenizer and a context limit of 4,096 tokens. [Model weights and tokenizer](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/tree/9213176726f574b556790deb65791e0c5aa438b6)

```sh
bash tianyi/models/llama_3_2_1b_instruct/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

The tokenizer formats the five examples as successive user and assistant turns. The full MMLU five-shot run answered **6,485/14,042** questions correctly across 57 subjects, for a weighted accuracy of **0.461829**. [Dataset and scoring](../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate.py --model llama_3_2_1b_instruct
```
