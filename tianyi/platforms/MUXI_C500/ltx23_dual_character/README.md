# LTX-2.3 Dual Character on MetaX C500

Dual Character uses an IC-LoRA to animate a reference image with LTX-2.3.
The [workflow](../../../models/ltx23_dual_character/workflow.json) sets the
adapter strength to 0.8 and the first-frame strength to 0.9. It generates
33 frames at 960 × 544 with synchronized audio and a target rate of 24 fps.

## Inference

On first use the launcher downloads the
[adapter](https://huggingface.co/SyFeee/LTX2.3-Dual-Character-en),
[LTX-2.3 checkpoint](https://huggingface.co/Lightricks/LTX-2.3) and
[Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2) on first use.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bear.jpg](../../../models/ltx23_dual_character/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx23_dual_character/run.sh \
  --image /workspace/tianyi/models/ltx23_dual_character/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/ltx23_dual_character/sample.mp4
```

## Evaluation

Run the [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md#metax-c500)
to generate videos for the 15 fixed image and prompt pairs and score the ten
video dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_dual_character
```
