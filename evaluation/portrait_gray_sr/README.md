# Grayscale portrait super-resolution

```sh
python3 evaluation/portrait_gray_sr/evaluate.py --model keras_espcn
```

The 96 Commons portrait crops come from two events in 2025, after the evaluated checkpoint was published. Each 512 × 512 portrait is converted to grayscale. The centered 255 × 255 pixels serve as the reference, and Pillow bicubic downsampling gives the 85 × 85 model input. [Photographs and crop attribution](../commons_portraits/README.md)

Each reconstructed pixel is clipped to [0, 1]. PSNR uses peak 1 and full-frame float32 mean squared error before rounding. The evaluator writes display PNGs, individual scores and their arithmetic mean in dB.

## MetaX C500

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The evaluator uses the shared SavedModel inference and grayscale PSNR functions. [Keras ESPCN inference](../../tianyi/platforms/MUXI_C500/keras_espcn/README.md)

```sh
python3 -m evaluation.portrait_gray_sr.evaluate_MUXIC500 --model keras_espcn
```
