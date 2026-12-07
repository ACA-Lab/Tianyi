# Boogu Image 0.1 Turbo on MetaX C500

Boogu Image Turbo generates 1024 × 1024 images from text in four denoising steps. C500 shares the A100 BF16 weights, CPU offload, and DMD sampling settings. It uses the vendor FlashAttention and Triton RMSNorm kernels. The SwiGLU calculation uses FP32 intermediates and returns BF16 activations. [Published checkpoint](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo/tree/53ad54522023f64d049f7f38e4d679359ef3fb92)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned transformer, Qwen3-VL, and VAE weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/boogu_image_01_turbo/run.sh \
  --prompt 'a photograph of a ceramic bowl of lemons by a window' \
  --seed 42 --output /outputs/lemons.png
```

## Evaluation

Mean category accuracy was **1.00000** on both C500 and A100 over the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boogu_image_01_turbo
```
