# FancyVideo I2V on MLU590

[FancyVideo](https://github.com/360CVGroup/FancyVideo/tree/d8bac9dcd3dff1fe8df88bca0ee6181a586df1ce) animates a reference image from a text prompt. The [61-frame checkpoint](https://huggingface.co/qihoo360/FancyVideo/tree/4b4b3e8f74e06b2dd815c0b17d87018774d789c8) uses CV-VAE and ResAdapter v2 with the Pixar Renderman SD 1.5 base. The MLU runner shares the A100 sampling settings and uses the Cambricon xFormers kernels.

## Inference

The first run downloads FancyVideo, SD 1.5 and CLIP. The VAE decodes 16 latent frames into a 768 × 768 video at 25 fps.

Example input · [bear.jpg](../../../models/fancyvideo_i2v/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/fancyvideo_i2v/run.sh \
  --image /workspace/tianyi/models/fancyvideo_i2v/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/fancyvideo_i2v/sample.mp4
```

## Evaluation

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) generates 15 clips using seeds 42–56. With TF32 disabled for matrix multiplication and enabled for convolution, the ten-dimension mean was 0.735229 on MLU590 and 0.708010 on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model fancyvideo_i2v
```
