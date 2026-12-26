# Pexels video reconstruction

```bash
python3 evaluation/pexels_reconstruction/evaluate.py --model lightx2v_wan21_vae
```

The ten clips cover the sorted list of 50 MP4s visible in the [ZipMo Pexels evaluation folder](https://drive.google.com/drive/folders/17uDsvyOD34vkbQk3-LJvGtlhCddHjgrP) at ten evenly spaced positions, including both endpoints. The archived run used the first 17 decoded frames from each clip, resized to 256 × 256 by OpenCV bilinear interpolation. The [manifest](fixtures.json) fixes the ten source files.

PSNR uses the RGB pixel MSE over all 17 frames of each reconstructed clip and reports the arithmetic mean across clips. The archived result was **29.4040519658955 dB** on one NVIDIA A100 with CUDA 12.4 and PyTorch 2.6. Training-set overlap is unknown.

## MetaX C500

```sh
python3 -m evaluation.pexels_reconstruction.evaluate_MUXIC500 --model lightx2v_wan21_vae
```

The evaluator downloads the same ten clips and uses FP32 VAE encoding and
decoding. The archived C500 reconstruction score was **29.40416523829176 dB**.
[Inference setup](../../tianyi/platforms/MUXI_C500/lightx2v_wan21_vae/README.md)
