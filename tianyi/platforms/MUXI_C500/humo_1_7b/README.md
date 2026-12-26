# HuMo 1.7B on MetaX C500

HuMo generates video from a text prompt, a reference image, and audio. The
text-image-audio pipeline generates 97 frames at 832 × 480 and 25 fps with
50 UniPC steps and text, image, and audio guidance of 7, 4, and 7.5.
[Published model](https://huggingface.co/bytedance-research/HuMo/tree/3a4a1610d399a5cbb932d54dc229944029803ff7)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. Omit `--audio` to use the author's
demo clip.

Example input · [input.jpg](../../../models/humo_1_7b/input.jpg)

```sh
bash tianyi/platforms/MUXI_C500/humo_1_7b/run.sh \
  --image /workspace/tianyi/models/humo_1_7b/input.jpg \
  --prompt 'A person looks toward the camera.' \
  --seed 42 --output /outputs/humo.mp4
```

The VBench-I2V evaluator runs the same 15 image and prompt pairs as A100,
with the author's demo audio for each clip. The ten-dimension CPU scores
were **0.821455** on C500 and **0.822123** for the A100 clips.
[Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model humo_1_7b
```
