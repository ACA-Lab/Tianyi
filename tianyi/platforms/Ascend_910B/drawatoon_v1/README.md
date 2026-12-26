# Drawatoon v1 on Ascend 910B

Generate a 512 × 512 image in 30 steps. The runner downloads the [weights](<https://huggingface.co/fumeisama/drawatoon-v1>) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/drawatoon_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/drawatoon_v1/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model drawatoon_v1
```
