# SDXL PiDiNet Sketch Adapter on MetaX C500

The [sketch adapter](https://huggingface.co/TencentARC/t2i-adapter-sketch-sdxl-1.0/tree/cc3c4e3362296c6825c370b83838306723ece983)
guides SDXL with the outlines of a reference image. The runner extracts
the edges with [PiDiNet](https://huggingface.co/lllyasviel/Annotators/blob/982e7edaec38759d914a963c48c4726685de7d96/table5_pidinet.pth)
and uses your prompt to describe the result. The first run downloads both
models and [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference),
set `MUXI_RENDER_DEVICE` to your card's render node and put a photo at
`outputs/reference.jpg`. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/t2i_adapter_pidinet_sdxl/run.sh \
  --image /outputs/reference.jpg --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/t2i_adapter_pidinet_sdxl/bench.png
```

Both platforms use the [A100 configuration](../../../models/t2i_adapter_pidinet_sdxl/config.json).
PiDiNet extracts filtered edges in FP32. SDXL denoises in FP16 and the
VAE decodes in FP32. Both runs use 1024 × 1024 pixels, 20 Euler steps,
guidance 5 and adapter strength 0.8. A seeded CPU generator supplies the
initial noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs each prompt with
a COCO reference. Use the full set of 553 prompts with seeds 42–594.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model t2i_adapter_pidinet_sdxl --full
```

Images and scores go to `outputs/t2i_adapter_pidinet_sdxl/geneval553_muxic500/`.
Add `--score-only` to rescore the saved images.
