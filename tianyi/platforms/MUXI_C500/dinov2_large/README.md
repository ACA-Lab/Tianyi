# DINOv2 Large on MetaX C500

DINOv2 Large encodes an image as a 1,024-dimensional vector. Both platforms use the checkpoint's original image processor and FP16 weights, then normalize the final CLS token in FP32. [DINOv2 weights](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c)

## Inference

Build the shared C500 image, select a render node and place the input image in the mounted output directory. The inference entry point downloads the Hugging Face checkpoint. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dinov2_large/run.sh \
  --image /outputs/orchid.jpg --output /outputs/orchid.npy
```

## Evaluation

Both platforms ranked the same-taxon photo first for **20 of 26** iNaturalist queries. The evaluator downloads the original photos and uses batches of eight. [iNaturalist evaluation](../../../../evaluation/inaturalist_images/README.md)

```sh
python3 -m evaluation.inaturalist_images.evaluate_MUXIC500 --model dinov2_large
```
