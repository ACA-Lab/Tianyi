# TencentARC Flux-Mini

Generate 512 × 512 images with the distilled 3.2B transformer and FLUX.1-dev text encoders, tokenizers, scheduler and VAE. The archived run used 20 steps, guidance 3.5, a CPU generator and one A100. The transformer and text encoders used BF16. The VAE decoded in FP32. [Model description](https://huggingface.co/TencentARC/flux-mini/tree/ecd985ffc2f074c69cfbb3d8f8eb7dfd78f31867) · [Configuration](config.json)

The launcher downloads the checkpoint, the author’s `model.py` and `layers.py`, and the accompanying FLUX.1 [dev] Non-Commercial License from the same pinned revision. It imports the author’s bundled Python architecture when loading the model. [License](https://huggingface.co/TencentARC/flux-mini/blob/ecd985ffc2f074c69cfbb3d8f8eb7dfd78f31867/LICENSE.md)

```sh
bash tianyi/models/tencent_flux_mini/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/tencent_flux_mini/bench.png
```

GenEval accepted 57/80 single-object images and 3/20 two-object images across 100 prompts. Mean category accuracy was **0.43125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model tencent_flux_mini
```
