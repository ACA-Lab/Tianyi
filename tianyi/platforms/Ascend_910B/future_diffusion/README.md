# Future Diffusion on Ascend 910B

The runner downloads [Future Diffusion](https://huggingface.co/nitrosocke/Future-Diffusion) and uses the [A100 sampling settings](../../../models/future_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/future_diffusion/run.sh --prompt 'future style, a glass greenhouse on Mars' --seed 42 --output /outputs/future_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model future_diffusion
```
