# Z-Image-Turbo on MetaX C500

Z-Image-Turbo generates images from text using the distilled Z-Image model. C500 loads the original BF16 weights on one card and generates 1024 × 1024 images with nine steps, guidance 0, and a CUDA seed. The runner downloads the pinned checkpoint on first use. [Z-Image-Turbo weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/z_image_turbo/run.sh \
  --prompt "A photo of a bench in a garden" --seed 42 --output /outputs/z-image-turbo.png
```

## Evaluation

The 100-prompt GenEval run scored **0.950** on C500 and **0.925** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo
```
