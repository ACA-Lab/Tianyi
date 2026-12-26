# MOVA-360p on MetaX C500

MOVA animates a reference image and generates synchronized audio from the same prompt. The 360p preset produces 193 frames at 640 × 352 and 24 fps. It uses BF16, 50 denoising steps, guidance 5, sigma shift 5, and leaf-level CPU offload. The launcher downloads the same checkpoint used by the A100 entry point. [MOVA checkpoint](https://huggingface.co/OpenMOSS-Team/MOVA-360p/tree/eab4aa91d6d5eb515e259a0c8533c90062b117a5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated card.

Example input · [input.jpg](../../../models/mova_360p/input.jpg)

~~~sh
tianyi/platforms/MUXI_C500/mova_360p/run.sh \
  --image /workspace/tianyi/models/mova_360p/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/mova.mp4
~~~

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) downloads the 15 reference images, generates one clip per image and scores the video across ten dimensions.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model mova_360p
~~~
