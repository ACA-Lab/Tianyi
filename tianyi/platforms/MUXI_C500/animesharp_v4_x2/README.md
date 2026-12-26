# AnimeSharp V4 2× on MetaX C500

AnimeSharp V4 Fast is a 2× super-resolution model based on RCAN. The C500 entry point runs the published checkpoint in FP32 through Spandrel. Each of the 14 low-resolution Set14 images fits in one A100 tile and is processed as a full image on both platforms. [Published checkpoint](https://huggingface.co/Kim2091/2x-AnimeSharpV4/tree/1a9339b5c308ab3990f6233be2c1169a75772878)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bench-128.png](../../../models/animesharp_v4_x2/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/animesharp_v4_x2/run.sh \
  --image /workspace/tianyi/models/animesharp_v4_x2/bench-128.png \
  --output /outputs/restored.png
```

The [Set14 benchmark](../../../../evaluation/set14_sr/README.md) downloads the released bicubic 2× pairs and computes luminance PSNR after shaving two border pixels. The archived mean was 31.3219 dB on C500 and 31.3216 dB on A100.

```sh
python3 -m evaluation.set14_sr.evaluate_MUXIC500 --model animesharp_v4_x2
```
