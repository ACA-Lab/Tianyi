# Boogu Image 0.1 Turbo FP8 on MetaX C500

Boogu Turbo generates images in four steps. Both platforms load the published FP8 checkpoint and use its stored scales to dequantize the transformer and text encoder to BF16 in memory. The acceptance settings use 1024 × 1024 images, text and image guidance of 1.0, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Boogu checkpoint](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo-fp8/tree/ef4a85f4476b0d2c748cff41ee8da56f09df8ec4)

```sh
bash tianyi/platforms/MUXI_C500/boogu_image_01_turbo_fp8/run.sh \
  --prompt 'a photo of a wooden bench beside a lake' --seed 42 --output /outputs/bench.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **1.0** on both platforms. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boogu_image_01_turbo_fp8
```
