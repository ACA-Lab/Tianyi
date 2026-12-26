# IP-Adapter SD1.5 with Kandinsky Text Prior on MetaX C500

The Kandinsky 2.2 prior turns a prompt into an image embedding. The
[ViT-G IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729)
uses that embedding to guide Stable Diffusion 1.5 without a reference image.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
[pinned weights](../../../models/ip_adapter_sd15_text_prior/config.json)
from Hugging Face. The prior draws noise on CPU and the adapter uses the same
seed on C500. Inference uses 50 DDIM steps, guidance 7.5 and adapter scale 1.
The FT-MSE VAE decodes the 512 × 512 image in FP16.

```sh
bash tianyi/platforms/MUXI_C500/ip_adapter_sd15_text_prior/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first
100 prompts with seeds 42–141, as on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ip_adapter_sd15_text_prior
```
