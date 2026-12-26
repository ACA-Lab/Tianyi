# LTX-2.3 Googly Eyes on MetaX C500

[Googly Eyes](https://huggingface.co/TheBurgstall/ltx-2.3-googlyeyes-lora)
is a video LoRA for [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3).
The [A100 workflow](../../../models/ltx23_googlyeyes/workflow.json) turns
a still image into a slow zoom and uses it to guide a 17-frame clip at
576 × 320 and 24 fps. Both platforms use eight Euler ancestral CFG++ steps,
CFG 1, Googly Eyes strength 1 and distilled LoRA strength 0.5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. Run from the repository root. The launcher downloads
the checkpoint, both LoRAs and the [Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2)
on first use.

Example input · [bear.jpg](../../../models/ltx23_googlyeyes/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx23_googlyeyes/run.sh \
  --image /workspace/tianyi/models/ltx23_googlyeyes/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/ltx23_googlyeyes/sample.mp4
```

## Evaluation

Generate clips from the 15 [VBench I2V](../../../../evaluation/vbench_i2v/README.md)
image–prompt pairs with seeds 42–56 and average ten dimension scores on the CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_googlyeyes
```
