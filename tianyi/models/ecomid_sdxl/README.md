# SDXL EcomID

Generate a 512 × 512 image from a prompt and the author's published `21.png` face reference on one A100. The launcher fetches the fixed reference and model weights.

```sh
bash tianyi/models/ecomid_sdxl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ecomid_sdxl/bench.png
```

The original run used InstantID strength 0.3, ControlNet strength 0.8 and the fidelity preset. Face analysis, EVA and the PuLID projections use the CPU. The diffusion model and text encoder use FP16, and the VAE decodes in FP32. The sampler follows the frozen Diffusers Euler sigma table for 50 steps with CFG 7.5. [Model and author reference](https://huggingface.co/alimama-creative/SDXL-EcomID/tree/53d3ef774c6482e73736d755cbcac13e502c8c53) · [Workflow](workflow.json) · [InsightFace model terms](https://github.com/deepinsight/insightface#license)

Run the full reference-conditioned GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model ecomid_sdxl
```

All 100 prompts used the same face reference. The archived detector marked 26/80 single-object and 5/20 two-object images correct, for a mean category accuracy of **0.2875**. These categories measure requested object presence in the generated images. [GenEval protocol](../../../evaluation/geneval/README.md)
