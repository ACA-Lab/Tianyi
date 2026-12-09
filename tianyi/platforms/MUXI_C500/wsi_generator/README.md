# WSI Generator on MetaX C500

WSI Generator uses DDPM to generate 256 × 256 histology patches. The C500 and A100 launchers use the same FP32 checkpoint, 250 denoising steps, and CPU generator seed `42 + position`. The launcher downloads the checkpoint on first use. [Published checkpoint](https://huggingface.co/kaveh/wsi_generator/tree/6415238fa84cccb59e77104d955bc9d4d817d26d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated card's render node.

```bash
tianyi/platforms/MUXI_C500/wsi_generator/run.sh --count 4 --output-dir /outputs/wsi_generator
```

The evaluation compares 10,000 generated patches with the 7,180 validation patches from CRC-VAL-HE-7K. [Evaluation protocol](../../../../evaluation/wsi_crc_fid/README.md)

```bash
python3 -m evaluation.wsi_crc_fid.evaluate_MUXIC500
```
