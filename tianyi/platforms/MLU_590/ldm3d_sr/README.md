# LDM3D-SR on MLU590

Intel's [LDM3D-SR checkpoint](https://huggingface.co/Intel/ldm3d-sr/tree/6e208e7b2d9ad9ed5bfc1a20ccf998324cf7d961) jointly upsamples RGB images and aligned 16-bit depth maps. It uses the same 30-step DDIM settings as the A100 runner and outputs 512 × 512 RGB and depth images.

Example inputs · [room-rgb-256.png](../../../models/ldm3d_sr/room-rgb-256.png) · [room-depth-256.png](../../../models/ldm3d_sr/room-depth-256.png)

```sh
bash tianyi/platforms/MLU_590/ldm3d_sr/run.sh \
  --rgb /workspace/tianyi/models/ldm3d_sr/room-rgb-256.png \
  --depth /workspace/tianyi/models/ldm3d_sr/room-depth-256.png \
  --prompt 'a high quality photograph of an indoor scene' \
  --seed 42 --output-dir /outputs/upscaled
```

```sh
python3 evaluation/eth3d_rgbd_super_resolution/evaluate_MLU590.py --model ldm3d_sr
```

The benchmark uses 15 ETH3D views and reports RGB PSNR and relative depth error. [Dataset and scoring](../../../../evaluation/eth3d_rgbd_super_resolution/README.md)
