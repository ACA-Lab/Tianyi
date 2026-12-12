# FLUX.1 Schnell–Dev Merged

The [merged transformer](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged) is loaded from its original single file. The launcher downloads the FLUX.1-dev encoders and VAE separately. The transformer and FP32 VAE decoder run on the first A100. Both text encoders run on the second.

```bash
GPU_ID=0,1 bash tianyi/models/flux_schnell_dev_merged/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
```

```bash
GPU_ID=0,1 python3 evaluation/geneval/evaluate.py --model flux_schnell_dev_merged
```

[GenEval100](../../../evaluation/geneval/) uses the model card’s eight-step first pass at 1024 × 1024 with FlowMatch Euler, guidance 3.5 and a seeded CPU generator. The A100 score was **0.95000** (80/80 single-object and 18/20 two-object prompts).
