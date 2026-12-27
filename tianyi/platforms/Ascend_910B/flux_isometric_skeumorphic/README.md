# FLUX Isometric Skeumorphic 3D on Ascend 910B

The [isometric LoRA](https://huggingface.co/multimodalart/isometric-skeumorphic-3d-bnb) runs on [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) at 512 × 512 with 20 steps and guidance 3.5.

```bash
bash tianyi/platforms/Ascend_910B/flux_isometric_skeumorphic/run.sh --prompt 'An isometric view of a bakery with a striped awning' --seed 42 --output /outputs/flux_isometric_skeumorphic.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_isometric_skeumorphic
```
