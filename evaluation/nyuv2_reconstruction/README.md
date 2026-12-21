# NYUv2 RGB tokenizer reconstruction

```sh
python3 evaluation/nyuv2_reconstruction/evaluate.py --model emu35_vision_tokenizer
```

The evaluation reads the 100 zero-based rows in `indices.json` from the NYU Depth V2 labeled MAT file. These rows correspond to the frozen subset of the DSINE NYUv2 test list. Each exported test frame was matched to its unique nearest RGB frame among all 1,449 labeled frames at 32 × 24 resolution. The evaluator uses the RGB pixels from the MAT file. [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [Frozen MAT download](https://huggingface.co/andrew-healey/nyuv2/tree/742f4d8a35f024263c6a9f7f316954b06ec5a817)

Each 640 × 480 RGB frame is resized to 256 × 256 with Pillow bicubic interpolation. The tokenizer normalizes the input to [−1, 1], reconstructs the frame, clamps the result, and rounds it to 8-bit RGB. The resized input is the reference. The output directory contains the reconstruction PNGs, discrete tokens, scores for each frame and their arithmetic means.

PSNR uses peak 255 and a value of 99 dB for identical images. SSIM uses an 11 × 11 Gaussian window with sigma 1.5, reflected boundaries and the normalized RGB constants 0.01² and 0.03². All pixels and channels contribute to each score.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluation uses the same MAT file, 100 row indices, resize, and RGB metrics as A100. It saves the images, token indices and metrics under `outputs/emu35_vision_tokenizer/nyuv2_reconstruction_muxic500`. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.nyuv2_reconstruction.evaluate_MUXIC500 --model emu35_vision_tokenizer
```
