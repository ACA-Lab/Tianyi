# AnimaYume v0.2 on Ascend 910B

The launcher downloads the [AnimaYume checkpoint, Qwen encoder and VAE](https://huggingface.co/duongve/AnimaYume) and runs ComfyUI on one 910B.

```bash
bash tianyi/platforms/Ascend_910B/anima_yume/run.sh --prompt 'a train at a snowy station' --seed 42 --output /outputs/train.png
python3 -m evaluation.geneval.evaluate_ascend910b --model anima_yume
```

[GenEval](../../../../evaluation/geneval/) uses 100 prompts at 512 × 512, 25 ER SDE steps and CFG 4.
