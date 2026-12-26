# Seawolf K9 FLUX.1 LoRA on MetaX C500

The [K9 LoRA](https://huggingface.co/seawolf2357/flux-lora-military-artillery-k9)
adapts FLUX.1-dev for images of the K9 howitzer. The pipeline generates
1024 × 1024 images in 28 FlowMatch Euler steps with guidance 3.5.
It uses FP16 for denoising and FP32 for VAE decoding.

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/seawolf_flux_k9/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#seawolf-k9-on-c500)
uses the first 100 prompts with CPU seeds 42–141. The overall score
averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seawolf_flux_k9
```
