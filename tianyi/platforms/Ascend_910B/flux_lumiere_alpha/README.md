# FLUX Lumière Alpha on Ascend 910B

The [Lumière workflow](../../../models/flux_lumiere_alpha/workflow.json) renders 1408 × 1408 images. The runner downloads [Lumière](https://huggingface.co/aixonlab/flux.1-lumiere-alpha) and the text encoders from Hugging Face and the [VAE](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) from ModelScope.

```bash
bash tianyi/platforms/Ascend_910B/flux_lumiere_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lumiere_alpha/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_lumiere_alpha
```
