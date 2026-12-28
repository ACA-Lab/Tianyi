# 7th Test on Ascend 910B

The runner downloads [7th Test](https://huggingface.co/syaimu/7th_test) and applies the weighted negative prompt from the model configuration. Evaluation uses the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
bash tianyi/platforms/Ascend_910B/seventh_test/run.sh --prompt 'a bench under a tree' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model seventh_test
```
