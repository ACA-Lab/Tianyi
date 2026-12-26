# FLUX.1 Dev Scaled FP8 on Ascend 910B

Accept the [FP8 checkpoint](https://huggingface.co/black-forest-labs/FLUX.1-dev-FP8) and [VAE](https://huggingface.co/black-forest-labs/FLUX.1-dev) terms and run `hf auth login` on the host. The runner expands the scaled FP8 weights to BF16 on CPU before loading them on the NPU.

```bash
bash tianyi/platforms/Ascend_910B/flux_dev_scaled_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev_scaled_fp8/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_dev_scaled_fp8
```
