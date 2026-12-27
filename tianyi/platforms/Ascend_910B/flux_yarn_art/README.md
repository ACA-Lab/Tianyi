# FLUX Yarn Art on Ascend 910B

Apply the [Yarn Art LoRA](https://huggingface.co/linoyts/yarn_art_Flux_LoRA) to [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [20-step A100 settings](../../../models/flux_yarn_art/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_yarn_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_yarn_art/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_yarn_art
```
