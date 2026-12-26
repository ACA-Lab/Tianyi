# Remade 360 Orbit on MetaX C500

Remade 360 Orbit animates a reference image with a camera orbit. It applies
the [360 Orbit LoRA][adapter] at strength 1.0 to the [Wan 2.1 I2V FP8
checkpoint][base]. The shared A100 workflow uses 30 Euler steps with the
simple schedule, guidance 6 and shift 5. It writes 33 frames at 480 × 320
and 8 fps.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`. The launcher downloads the
checkpoint, encoder weights and LoRA from Hugging Face.

Example input · [bear.jpg](../../../models/remade_360_orbit/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/remade_360_orbit/run.sh \
  --image /workspace/tianyi/models/remade_360_orbit/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/orbit.mp4
```

The [VBench I2V evaluation][evaluation] uses 15 frozen image–prompt pairs.
It keeps the original prompts and averages ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_360_orbit
```

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[adapter]: https://huggingface.co/Remade-AI/360-Orbit/tree/f22f9e46069d752dd0ab7a54c056de4113eedd82
[base]: https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d
[evaluation]: ../../../../evaluation/vbench_i2v/README.md
