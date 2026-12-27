# Juggernaut XI v11 on Ascend 910B

Generate a 512 × 512 image with [Juggernaut XI v11](https://huggingface.co/RunDiffusion/Juggernaut-XI-v11).

```bash
bash tianyi/platforms/Ascend_910B/juggernaut_xi_v11/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xi_v11.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model juggernaut_xi_v11
```
