# ATI on MetaX C500

ATI animates a reference image with a text prompt and point trajectories. The C500 launcher uses the author's single-device offload path. It loads the same weights as A100 in BF16 and uses 40 UniPC steps, guidance 5 and shift 5. The output has 81 frames at 16 fps and preserves the input aspect ratio within a 832 × 480 pixel budget. [ATI weights](https://huggingface.co/bytedance-research/ATI/tree/a92e2fac1f89b68f0c251942888dbdc0c15bcc4e) · [Author code and track examples](https://github.com/bytedance/ATI/tree/1a002caf7bb55cfb016dcc670c357bd803af3a0d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher uses the author's fish track by default. Pass `--track /outputs/track.pth` to use your own.

Example input · [bear.jpg](../../../models/ati/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ati/run.sh \
  --image /workspace/tianyi/models/ati/bear.jpg \
  --prompt 'A brown bear holds a fish in the river.' \
  --seed 42 --output /outputs/ati/sample.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses the same fish track, input images and seeds as A100. CPU scoring averaged 0.840999 across ten dimensions on the archived C500 videos, compared with 0.843435 for A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ati
```
