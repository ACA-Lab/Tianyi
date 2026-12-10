# FLUX.1 Schnell–Dev Merged

The [merged transformer](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged) is loaded from its original single file. The launcher downloads the FLUX.1-dev encoders and VAE separately. The first A100 runs the transformer and FP32 VAE decoder. The second runs both FP16 text encoders.

```bash
GPU_ID=0,1 bash tianyi/models/flux_schnell_dev_merged/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
GPU_ID=0,1 python3 -m evaluation.geneval.evaluate --model flux_schnell_dev_merged
```

The evaluation uses the model card’s eight-step setting with Euler sampling, guidance 3.5 and 1024 × 1024 images. Both platforms scored **0.95** on the same 100 GenEval prompts and CPU seeds. [GenEval protocol](../../../evaluation/geneval/README.md)
