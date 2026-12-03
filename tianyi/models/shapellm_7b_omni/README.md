# ShapeLLM 7B Omni

The archived A100 run evaluated the language component on physical commonsense questions. Inference scores the conditional log likelihood of a supplied continuation using BF16 and PyTorch SDPA. [Model weights and tokenizer](https://huggingface.co/yejunliang23/ShapeLLM-7B-omni/tree/b9922e4feb9bfbffe5f1c9941146b8a8f1fb124e)

```sh
bash tianyi/models/shapellm_7b_omni/run.sh --prompt 'Question: How can you dry a wet plate? Answer:' --continuation 'Use a clean towel.'
```

On 100 PIQA validation questions, ShapeLLM 7B Omni chose the correct solution in **52/100** cases. The evaluation divides each solution’s log likelihood by its character count. [Dataset and scoring](../../../evaluation/piqa/README.md)

```sh
python3 evaluation/piqa/evaluate.py --model shapellm_7b_omni
```
