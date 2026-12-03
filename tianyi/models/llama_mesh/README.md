# LLaMA-Mesh

The archived A100 run evaluated the language component on physical commonsense questions. Inference scores the conditional log likelihood of a supplied continuation using BF16 and PyTorch SDPA. [Model weights and tokenizer](https://huggingface.co/Zhengyi/LLaMA-Mesh/tree/8744c58e8cbbaa0be1e9111adf2f4962e5d8ff2c)

```sh
bash tianyi/models/llama_mesh/run.sh --prompt 'Question: How can you dry a wet plate? Answer:' --continuation 'Use a clean towel.'
```

On 100 PIQA validation questions, LLaMA-Mesh chose the correct solution in **77/100** cases. The evaluation divides each solution’s log likelihood by its character count. [Dataset and scoring](../../../evaluation/piqa/README.md)

```sh
python3 evaluation/piqa/evaluate.py --model llama_mesh
```
