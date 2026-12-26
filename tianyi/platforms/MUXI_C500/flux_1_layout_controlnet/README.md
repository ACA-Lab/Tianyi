# FLUX.1 Layout ControlNet on MetaX C500

FLUX.1 Layout ControlNet generates an RGB image from a semantic layout and a text prompt. C500 uses the same BF16 weights and sequential CPU offload as A100. The shared sampler generates 512 × 512 images in eight steps, with guidance 7 and conditioning scale 0.7. [ControlNet weights][controlnet] · [FLUX.1-dev base][base]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [room-layout.png](../../../models/flux_1_layout_controlnet/room-layout.png)

~~~sh
tianyi/platforms/MUXI_C500/flux_1_layout_controlnet/run.sh \
  --layout /workspace/tianyi/models/flux_1_layout_controlnet/room-layout.png \
  --prompt 'A modern furnished living room.' \
  --seed 42 --output /outputs/living_room.png
~~~

The [SpatialGen evaluation][evaluation] uses one published layout and its paired RGB frame. It reports pixel PSNR in dB.

~~~sh
python3 -m evaluation.spatialgen_layout.evaluate_MUXIC500
~~~

[controlnet]: https://huggingface.co/manycore-research/FLUX.1-Layout-ControlNet/tree/959cc24751d52088a6d70f6e9fe521c793324e6c
[base]: https://modelscope.cn/models/black-forest-labs/FLUX.1-dev
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/spatialgen_layout/README.md
