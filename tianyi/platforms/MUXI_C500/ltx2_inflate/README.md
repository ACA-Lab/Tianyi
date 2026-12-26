# LTX-2 Inflate It on MetaX C500

[Inflate It](https://huggingface.co/kabachuha/ltx2-inflate-it) animates a
subject in a photo as it fills with air. The [A100 workflow](../../../models/ltx2_inflate/workflow.json)
adds `infl4t3 it` to the prompt, applies the adapter at strength 1 and
loads the distilled LoRA at 0.5 for both the model and the text projection.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to the allocated card. The first run downloads the adapter,
[LTX-2 weights](https://huggingface.co/Lightricks/LTX-2) and
[Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2).

Example input · [bear.jpg](../../../models/ltx2_inflate/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx2_inflate/run.sh \
  --image /workspace/tianyi/models/ltx2_inflate/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/inflate.mp4
```

The FP8 checkpoint uses BF16 sampling with eight Euler ancestral CFG++
steps and CFG 4. The video has 121 frames at 576 × 320 and 24 fps.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 clips
with seeds 42–56. Each clip starts in a fresh ComfyUI process.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_inflate
```
