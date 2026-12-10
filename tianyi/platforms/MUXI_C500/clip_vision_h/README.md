# CLIP ViT-H/14 Vision on MetaX C500

This CLIP vision encoder projects an RGB image into a 1,024-dimensional
embedding. C500 and A100 use the same FP16 checkpoint, 224 × 224 bicubic
resize, CLIP channel normalization and FP32 embedding normalization.
[Checkpoint](https://huggingface.co/Comfy-Org/Wan-2.1/tree/d6258323e18f14c60d37899da97ca555f3118259)

## Inference

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render
node and put an image at `outputs/orchid.jpg`. The launcher downloads the
weights from Hugging Face on first use.
[C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/clip_vision_h/run.sh \
  --image /outputs/orchid.jpg --output /outputs/orchid.npy
```

## Evaluation

The iNaturalist evaluator downloads the same 26 flower photos for both
platforms and ranks them by cosine similarity. The correct taxon ranked
first for 18 of 26 photos on each platform.
[iNaturalist evaluation](../../../../evaluation/inaturalist_images/README.md)

```sh
python3 -m evaluation.inaturalist_images.evaluate_MUXIC500 --model clip_vision_h
```
