# Intel LDM3D-SR on Ascend 910B

[LDM3D-SR](https://huggingface.co/Intel/ldm3d-sr) upscales an RGB image and a depth map to 512 × 512. The output depth PNG stores 16-bit values.

```sh
tianyi/platforms/Ascend_910B/ldm3d_sr/run.sh \
  --rgb /workspace/tianyi/models/ldm3d_sr/room-rgb-256.png \
  --depth /workspace/tianyi/models/ldm3d_sr/room-depth-256.png \
  --prompt "a high quality photograph of an indoor scene" --seed 42 --output-dir /outputs
python3 -m evaluation.eth3d_rgbd_super_resolution.evaluate_ascend910b
```

On 15 [ETH3D](https://huggingface.co/datasets/Uniiii/eth3d_v2) views, RGB PSNR averaged **21.7353 dB** (A100 **21.7568 dB**) and depth AbsRel averaged **0.25350**.
