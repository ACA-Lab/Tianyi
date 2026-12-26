# GoPro deblurring on 100 center crops

```sh
python3 evaluation/gopro_deblur/evaluate.py --model maxim_s3_gopro
```

The GoPro test split pairs blurred photographs with aligned sharp targets. The 100 frames span the sorted list of 1,111 test pairs, including both endpoints. For sample index `i`, the frame index is `i * 1110 // 99`. Each pair contributes its central 256 × 256 RGB pixels. The frame manifest identifies the selected ZIP ranges in the dataset author's release. [GoPro dataset](https://huggingface.co/datasets/snah/GOPRO_Large/tree/592978466ae510d2734b199cad2fc79a346bda1c) · [Dataset authors](https://github.com/SeungjunNah/DeepDeblur_release)

The evaluator compares each rounded 8-bit output with the sharp target in float32 RGB scaled to [0, 1]. It saves the 100 restored crops, per-frame PSNR in dB and their arithmetic mean.

## MetaX C500

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The C500 launcher uses the same GoPro frame selection and PSNR calculation. [MAXIM inference](../../tianyi/platforms/MUXI_C500/maxim_s3_gopro/README.md)

```sh
python3 -m evaluation.gopro_deblur.evaluate_MUXIC500 --model maxim_s3_gopro
```
