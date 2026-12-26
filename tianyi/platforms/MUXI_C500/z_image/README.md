# Z-Image on MetaX C500

Z-Image generates images from text. The C500 runner loads the pinned BF16 base checkpoint and uses the same 720 × 1280 output, 50 sampling steps, guidance 4, and CUDA seed as A100. [Z-Image weights](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/z_image/run.sh \
  --prompt "A photo of a bench in a garden" --seed 42 --output /outputs/z-image.png
```

## Evaluation

The 100-prompt GenEval run scored **0.94375** on C500 and **0.975** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image
```
