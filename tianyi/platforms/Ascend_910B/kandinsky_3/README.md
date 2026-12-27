# Kandinsky 3 on Ascend 910B

[Kandinsky 3](https://huggingface.co/kandinsky-community/kandinsky-3) generates 512 × 512 images in FP16 with 50 DDPM steps.

```bash
bash tianyi/platforms/Ascend_910B/kandinsky_3/run.sh --prompt 'A steam train crossing a bridge in autumn' --seed 42 --output /outputs/kandinsky_3.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model kandinsky_3
```
