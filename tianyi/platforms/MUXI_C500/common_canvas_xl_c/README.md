# CommonCanvas XL-C on MetaX C500

CommonCanvas XL-C is an SDXL text-to-image model trained on Creative Commons images. C500 uses the A100 inference code and the same FP16 checkpoint, with 768 × 768 images, 25 Euler ancestral steps, and guidance 7. The runner downloads the pinned weights on first use. [CommonCanvas XL-C weights](https://huggingface.co/common-canvas/CommonCanvas-XL-C/tree/6e5753ae3eebce4c841f5d49c060212cd03140ed)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/common_canvas_xl_c/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/common-canvas.png
```

## Evaluation

The 100-prompt GenEval run scored **0.750** on C500 and **0.7375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model common_canvas_xl_c
```
