# LLaMA-Mesh on MLU590

LLaMA-Mesh is a Llama 3.1 8B model that represents vertices and faces as text.
The launcher loads the released BF16 weights and reports the log likelihood
of a continuation. [Model card](https://huggingface.co/Zhengyi/LLaMA-Mesh)

```bash
bash tianyi/platforms/MLU_590/llama_mesh/run.sh \
    --prompt 'Question: How do I cool a cup of tea?' --continuation 'Add ice.'
```

The evaluation scores the two answers in each of 100 fixed PIQA questions.
It chooses the answer with the higher log likelihood per character.

```bash
python3 evaluation/piqa/evaluate_MLU590.py --model llama_mesh
```
