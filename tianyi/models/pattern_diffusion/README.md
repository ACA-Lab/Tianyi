# Pattern Diffusion

[Pattern Diffusion](https://huggingface.co/Arrexel/pattern-diffusion/tree/89dbf0d25ec8621d880bfa07edf8275cb1e176d6) generates seamless surface patterns from text. It is based on Stable Diffusion 2. The [author's example](https://huggingface.co/Arrexel/pattern-diffusion/blob/89dbf0d25ec8621d880bfa07edf8275cb1e176d6/README.md) uses 50 DDPM steps at 1024 × 1024. To hide seams, the pipeline shifts the latents during the first 40 steps and switches to circular padding after step 41.

## Inference

The launcher downloads the checkpoint from Hugging Face on first use.

```bash
bash tianyi/models/pattern_diffusion/run.sh --prompt 'a repeating pattern of blue flowers and green leaves on white cotton' --seed 42 --output /outputs/pattern_diffusion/sample.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141. Each image starts with zero padding.

```bash
python3 evaluation/geneval/evaluate.py --model pattern_diffusion
```
