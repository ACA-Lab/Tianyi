# TwinFlow Z-Image-Turbo on Ascend 910B

The runner downloads [TwinFlow Z-Image-Turbo](https://huggingface.co/inclusionAI/TwinFlow-Z-Image-Turbo/tree/bbb3e268784ed4349a49ca74a22fff1c29fb0646) and generates a 768 × 1024 image in four steps. The seed controls the initial noise. Each step also draws from the process-wide CPU generator.

```bash
bash tianyi/platforms/Ascend_910B/twinflow_z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model twinflow_z_image_turbo
```
