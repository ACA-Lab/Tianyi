# Intel LDM3D-SR on MetaX C500

LDM3D-SR uses a low-resolution RGB image, a matching 16-bit depth PNG and a text prompt to generate a 512 × 512 RGB-D pair. The C500 and A100 runs use the same FP16 checkpoint, 30 diffusion steps, guidance scale 9 and noise level 20. [Intel checkpoint](https://huggingface.co/Intel/ldm3d-sr/tree/6e208e7b2d9ad9ed5bfc1a20ccf998324cf7d961)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights from Hugging Face.

Example inputs · [room-rgb-256.png](../../../models/ldm3d_sr/room-rgb-256.png) · [room-depth-256.png](../../../models/ldm3d_sr/room-depth-256.png)

```sh
bash tianyi/platforms/MUXI_C500/ldm3d_sr/run.sh \
  --rgb /workspace/tianyi/models/ldm3d_sr/room-rgb-256.png \
  --depth /workspace/tianyi/models/ldm3d_sr/room-depth-256.png \
  --prompt 'a high quality photograph of an indoor scene' \
  --seed 42 --output-dir /outputs/ldm3d_sr
```

## Evaluation

```sh
python3 evaluation/eth3d_rgbd_super_resolution/evaluate_MUXIC500.py --model ldm3d_sr
```

The evaluation uses 15 public ETH3D views and reports mean RGB PSNR and depth AbsRel. C500 scored **21.7564 dB** and **0.252335**, compared with **21.7568 dB** and **0.252487** on A100. [Evaluation](../../../../evaluation/eth3d_rgbd_super_resolution)
