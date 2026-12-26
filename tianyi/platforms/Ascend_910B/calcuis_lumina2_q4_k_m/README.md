# Calcuis Lumina 2 Q4_K_M on Ascend 910B

The runner downloads the [weights](https://huggingface.co/calcuis/lumina-gguf) and generates a 1024 × 1024 image in 25 steps.

```bash
bash tianyi/platforms/Ascend_910B/calcuis_lumina2_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/calcuis_lumina2_q4_k_m/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model calcuis_lumina2_q4_k_m
```
