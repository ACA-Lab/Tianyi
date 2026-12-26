# AnimeSharp 4× on MetaX C500

AnimeSharp 4× is an ESRGAN super-resolution model. Both platforms upscale the full RGB input by 4× in FP32 with the same Spandrel checkpoint. [Published checkpoint](https://huggingface.co/Kim2091/AnimeSharp/tree/7696d95ced82b0c1f2a41f6ac73336133f0a90e1)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bench-128.png](../../../models/animesharp_x4/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/animesharp_x4/run.sh \
  --image /workspace/tianyi/models/animesharp_x4/bench-128.png \
  --output /outputs/restored.png
```

The [Set14 benchmark](../../../../evaluation/set14_sr/README.md) downloads 14 bicubic 4× pairs and shaves four border pixels before scoring. The archived mean luminance PSNR was 25.8294 dB on C500 and 25.8289 dB on A100.

```sh
python3 -m evaluation.set14_sr.evaluate_MUXIC500 --model animesharp_x4
```
