# FLUX Dev2Pro Single on MetaX C500

Dev2Pro Single pairs a [fine-tuned transformer](https://huggingface.co/bdsqlsz/flux1-dev2pro-single) with the FLUX.1-dev text encoders and VAE. The launcher downloads the transformer from Hugging Face and the base components from ModelScope. C500 uses eager attention in CLIP and shares the [A100 settings](../../../models/flux_dev2pro_single/config.json) for FP16 inference and FP32 decoding.

```sh
bash tianyi/platforms/MUXI_C500/flux_dev2pro_single/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev2pro_single/bench.png
```

The [GenEval run](../../../../evaluation/geneval/README.md) uses a CPU generator, 28 FlowMatch Euler steps and guidance 3.5 at 1024 × 1024. Both platforms scored **0.6875** on the first 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev2pro_single
```
