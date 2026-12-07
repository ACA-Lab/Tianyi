# ShapeLLM 7B Omni on MLU590

ShapeLLM-Omni extends Qwen2.5-VL with tokens for 3D shapes. This launcher uses
its language path to score a continuation with BF16 weights and SDPA.
[Model card](https://huggingface.co/yejunliang23/ShapeLLM-7B-omni)

```bash
bash tianyi/platforms/MLU_590/shapellm_7b_omni/run.sh \
    --prompt 'Question: How can you dry a wet plate? Answer:' \
    --continuation 'Use a clean towel.'
```

The evaluator chooses the answer with the higher log likelihood per character
on 100 fixed PIQA questions.

```bash
python3 evaluation/piqa/evaluate_MLU590.py --model shapellm_7b_omni
```
