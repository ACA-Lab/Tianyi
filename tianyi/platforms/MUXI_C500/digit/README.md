# DiGIT on MetaX C500

DiGIT uses two autoregressive stages to generate an image guided by the
semantics of an input image. The first stage samples semantic tokens and
the second stage samples image tokens for the 256 × 256 VQGAN decoder.
Both stages run in FP16. The C500 decoder computes two GroupNorm
operations in FP32 and returns FP16 activations.

With the shared C500 image and an allocated render node, put images in
class subdirectories under `outputs/input/` and run from the repository root.

```sh
tianyi/platforms/MUXI_C500/digit/run.sh --input-dir /outputs/input \
  --output-dir /outputs/generated
```

The launcher downloads both checkpoints, the semantic codebook and the encoder
and decoder weights. [DiGIT weights](https://huggingface.co/DAMO-NLP-SG/DiGIT/tree/5c4c40aa960745fdad3c2c41ebaba42c245e058c) · [DINOv2](https://github.com/facebookresearch/dinov2) · [VQGAN](https://huggingface.co/zideliu/vqgan)

```sh
python3 -m evaluation.digit_imagenetv2.evaluate_MUXIC500
```

The ImageNetV2 evaluation uses one input and one independent reference from
each of the 1,000 matched-frequency classes. It reports FID and KID.
[Evaluation](../../../../evaluation/digit_imagenetv2/README.md)
