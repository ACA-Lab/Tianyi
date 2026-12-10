# Intel LDM3D-SR

Generate a 512 × 512 RGB image and a 16-bit depth map from a low-resolution RGB-D pair and a text prompt. The one-A100 evaluation used FP16, 30 steps, guidance 9 and noise level 20. [Intel checkpoint](https://huggingface.co/Intel/ldm3d-sr/tree/6e208e7b2d9ad9ed5bfc1a20ccf998324cf7d961) · [Community pipeline](https://github.com/huggingface/diffusers/blob/275869dcae4ebcfee6a80253fdabc56033335020/examples/community/pipeline_stable_diffusion_upscale_ldm3d.py)

Example inputs · [room-rgb-256.png](room-rgb-256.png) · [room-depth-256.png](room-depth-256.png)

```sh
bash tianyi/models/ldm3d_sr/run.sh --rgb /workspace/tianyi/models/ldm3d_sr/room-rgb-256.png --depth /workspace/tianyi/models/ldm3d_sr/room-depth-256.png --prompt "a high quality photograph of an indoor scene" --output-dir /outputs/sr
python3 evaluation/eth3d_rgbd_super_resolution/evaluate.py --model ldm3d_sr
```

On 15 ETH3D views, mean RGB PSNR was **21.7567617078095 dB** and mean depth AbsRel was **0.2524866391586925**. [Evaluation](../../../evaluation/eth3d_rgbd_super_resolution/README.md)
