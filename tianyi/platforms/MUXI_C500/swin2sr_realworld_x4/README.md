# Swin2SR Real-World 4× on MetaX C500

Swin2SR Real-World uses a checkpoint trained for degraded images to reconstruct RGB images at four times their input width and height. C500 uses the same Transformers processor, FP32 checkpoint, and reconstruction code as A100. [Published checkpoint](https://huggingface.co/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr/tree/bb13f02e45e88d00b6c202b3fbe6a181af144606)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint from Hugging Face on the first run. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bench-128.png](../../../models/swin2sr_realworld_x4/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/swin2sr_realworld_x4/run.sh \
  --image /workspace/tianyi/models/swin2sr_realworld_x4/bench-128.png \
  --output /outputs/restored.png
```

## Evaluation

The evaluator uses the 100 official DIV2K validation pairs from the Track 1 bicubic 4× split. The mean RGB PSNR was **27.026727 dB** on C500 and **27.026785 dB** on A100. [DIV2K evaluation](../../../../evaluation/div2k_sr/README.md)

```sh
python3 -m evaluation.div2k_sr.evaluate_MUXIC500 --model swin2sr_realworld_x4
```
