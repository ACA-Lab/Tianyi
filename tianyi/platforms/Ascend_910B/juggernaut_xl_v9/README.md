# Juggernaut XL v9 on Ascend 910B

Generate a 512 × 512 image with [Juggernaut XL v9](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9).

```bash
bash tianyi/platforms/Ascend_910B/juggernaut_xl_v9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xl_v9.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model juggernaut_xl_v9
```
