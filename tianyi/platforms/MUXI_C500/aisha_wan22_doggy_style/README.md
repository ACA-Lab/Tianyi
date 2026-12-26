# Aisha Wan 2.2 Doggy Style on MetaX C500

Aisha Wan 2.2 Doggy Style animates a still image from a text prompt.
It uses a separate LoRA for each noise stage of [Wan 2.2 I2V](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers).
The C500 runner uses the [A100 settings](../../../models/aisha_wan22_doggy_style/config.json)
and runs 20 UniPC steps in BF16 with guidance 5 and flow shift 4.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the card's render node. The first run downloads
the base model and both adapters from Hugging Face.

The runner resizes the image to 288 × 448 and writes 17 frames at 8 fps to `outputs/bear.mp4`.

Example input · [bear.jpg](../../../models/aisha_wan22_doggy_style/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/aisha_wan22_doggy_style/run.sh \
  --image /workspace/tianyi/models/aisha_wan22_doggy_style/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates clips
from the same 15 images and prompts as the A100 run. The CPU judges score
ten dimensions, including subject consistency and camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model aisha_wan22_doggy_style
```
