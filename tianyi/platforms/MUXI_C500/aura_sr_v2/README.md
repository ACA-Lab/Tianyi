# AuraSR v2 on MetaX C500

AuraSR v2 upscales RGB images by 4× using overlapping tiles. It uses the same FP32 checkpoint, tile settings and per-image seed on C500 and A100. The first run downloads the pinned weights. [Checkpoint](https://huggingface.co/fal/AuraSR-v2/tree/ff452185a7c8b51206dd62c21c292e7baad5c3a3) · [Author code](https://github.com/fal-ai/aura-sr/tree/fb48e354c8c3ec4b747c859bc728293aa86b2efa)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bench-128.png](../../../models/aura_sr_v2/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/aura_sr_v2/run.sh \
  --image /workspace/tianyi/models/aura_sr_v2/bench-128.png --seed 42 \
  --output /outputs/aura_sr.png
```

## Evaluation

```sh
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model aura_sr_v2
```

On 96 Commons portraits, C500 scored **28.421844 dB** and A100 scored **28.422449 dB** in full-frame RGB PSNR. [Dataset and scoring](../../../../evaluation/portrait_sr/README.md)
