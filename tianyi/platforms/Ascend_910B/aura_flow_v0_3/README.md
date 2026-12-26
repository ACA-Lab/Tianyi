# AuraFlow v0.3 on Ascend 910B

Generate a 768 × 768 image in 20 steps. The runner downloads the [weights](<https://huggingface.co/fal/AuraFlow-v0.3>) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/aura_flow_v0_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/aura_flow_v0_3/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model aura_flow_v0_3
```
