# LTX-2.3 Character Storyboard on MetaX C500

The [Muapi storyboard LoRA](https://huggingface.co/Muapi/ltx_2.3_multi-ref-character-storyboard)
guides [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) with a reference
image. This entry uses the [A100 workflow](../../../models/ltx23_character_storyboard/workflow.json)
with a single image, a 768 × 512 center crop and LoRA strength 1. Eight
Euler ancestral CFG++ steps with guidance 1 produce 97 frames at 24 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz` for the seven noise draws during sampling.

The first run downloads the
LoRA, distilled checkpoint and [Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2)
from Hugging Face.

Example input · [bear.jpg](../../../models/ltx23_character_storyboard/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_character_storyboard/run.sh \
  --image /workspace/tianyi/models/ltx23_character_storyboard/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx23_character_storyboard/sample.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md#metax-c500)
uses 15 image and prompt pairs with seeds 42–56. The C500 scorer
averages ten dimension scores, including camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_character_storyboard
```
