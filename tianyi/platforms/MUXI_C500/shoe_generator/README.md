# Shoe Generator on MetaX C500

Shoe Generator is an unconditional DDPM that produces 128 × 128 RGB footwear images. C500 shares the A100 checkpoint and FP32 U-Net, running 1,000 DDPM steps with a seeded CUDA generator for each image. The launcher enables MACA's CUDA random compatibility mode. [Published checkpoint](https://huggingface.co/Apocalypse-19/shoe-generator/tree/2c2408be314647048f97691178487365c10df14b)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/shoe_generator/run.sh \
  --seed 42 --count 1 --output-dir /outputs/shoes
```

## Evaluation

Clean-FID compares 100 generated images with 300 photos from the frozen UT-Zappos test selection. On the same C500 scorer, FID was **182.2775** for the C500 outputs and **182.1658** for the A100 outputs. [Reference data and scoring](../../../../evaluation/clean_fid/README.md)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model shoe_generator
```
