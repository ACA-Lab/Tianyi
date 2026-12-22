# Pattern Diffusion

[Pattern Diffusion](https://huggingface.co/Arrexel/pattern-diffusion/tree/89dbf0d25ec8621d880bfa07edf8275cb1e176d6) generates seamless surface patterns from text. It is based on Stable Diffusion 2. The [author's example](https://huggingface.co/Arrexel/pattern-diffusion/blob/89dbf0d25ec8621d880bfa07edf8275cb1e176d6/README.md) uses 50 DDPM steps at 1024 × 1024. To hide seams, the pipeline shifts the latents during the first 40 steps and switches to circular padding after step 41.

## Inference

```bash
bash tianyi/models/pattern_diffusion/run.sh --prompt 'a repeating pattern of blue flowers and green leaves on white cotton' --seed 42 --output /outputs/pattern_diffusion/sample.png
```

## GenEval

On A100, [GenEval](../../../evaluation/geneval/README.md) accepted 27/80 single-object images and 1/20 two-object images. Mean category accuracy was **0.19375**.

```bash
python3 evaluation/geneval/evaluate.py --model pattern_diffusion
```
