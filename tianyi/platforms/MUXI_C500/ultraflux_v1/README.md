# UltraFlux-v1 on MetaX C500

UltraFlux-v1 generates images from text with a custom FLUX transformer and
partitioned VAE. The shared A100 inference code runs in BF16 with CPU
offload, 1024 × 1024 images, 50 steps, guidance 4 and a sequence limit of 512.
The first run downloads the [UltraFlux-v1 weights](https://huggingface.co/Owen777/UltraFlux-v1/tree/ca451fff6c7d6a8f51bf682a81ff3640fdd5117b).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

```bash
tianyi/platforms/MUXI_C500/ultraflux_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) evaluates the first 100
prompts with CPU seeds 42–141. C500 and A100 both scored 0.89375.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ultraflux_v1
```
