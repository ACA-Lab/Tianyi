# FLUX.1 Schnell–Dev Merged

The [merged transformer](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged) is loaded from its original single file. The launcher downloads the FLUX.1-dev encoders and VAE separately. The transformer and FP32 VAE decoder run on the first A100; both text encoders run on the second.

```bash
GPU_ID=0,1 bash tianyi/models/flux_schnell_dev_merged/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
GPU_ID=0,1 python3 -m evaluation.geneval.evaluate --model flux_schnell_dev_merged
```

The [GenEval100](../../../evaluation/geneval/) configuration uses the archived two-step settings at 1024×1024. The detector marked 74/80 single-object images and 8/20 two-object images correct, for a mean category accuracy of **0.6625**.
