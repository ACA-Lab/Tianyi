# ETH3D RGB-D super-resolution

```sh
python3 evaluation/eth3d_rgbd_super_resolution/evaluate.py --model ldm3d_sr
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to your allocated render node and run the same ETH3D protocol through the shared C500 image.

```sh
python3 evaluation/eth3d_rgbd_super_resolution/evaluate_MUXIC500.py --model ldm3d_sr
```

The C500 scores are in `outputs/ldm3d_sr/eth3d_rgbd_super_resolution_muxic500/metrics.json`.

Center-crop each 518 × 336 ETH3D view to a square, resize it to a 512 × 512 RGB reference and use a bicubic 256 × 256 copy as the model input. Fill missing depth from the nearest valid measurement in the range (0, 20] meters, encode it as uint16 and resize it with nearest-neighbor interpolation. The prompts identify the scene as indoor or outdoor. Seeds run from 42 to 56 in fixture order. [Source views](../eth3d_scene_depth/README.md)

Mean PSNR gives equal weight to the RGB images and uses the full 512 × 512 reference. The secondary depth AbsRel uses only pixels with an original valid measurement. This evaluation uses ETH3D in place of ImageNet-Val.
