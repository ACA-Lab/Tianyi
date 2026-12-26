# Clandestine XL 1.0 on MetaX C500

Clandestine XL 1.0 is an SDXL text-to-image model. C500 uses the A100 inference code with the original FP16 checkpoint, 512 × 512 images, 50 Euler steps, guidance 7.5, and a CPU random generator. The runner downloads the pinned checkpoint on first use. [Clandestine XL 1.0 weights](https://huggingface.co/yodayo-ai/clandestine-xl-1.0/tree/28b7fcc69971b5da1d01ced0be17c67ec9078a07)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/clandestine_xl_1_0/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/clandestine.png
```

## Evaluation

The 100-prompt GenEval run scored **0.600** on C500 and **0.59375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model clandestine_xl_1_0
```
