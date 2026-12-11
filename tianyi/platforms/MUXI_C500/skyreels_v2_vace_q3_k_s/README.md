# SkyReels V2 VACE Q3_K_S on MetaX C500

SkyReels V2 animates a reference image from a text prompt. The shared workflow
uses the 14B VACE checkpoint in Q3_K_S, 20 UniPC steps, guidance 5, and
49 frames at 832 × 480 and 16 fps. Set `MUXI_RENDER_DEVICE` to the allocated
render node and place the input image in the host's `outputs` directory.

```bash
bash tianyi/platforms/MUXI_C500/skyreels_v2_vace_q3_k_s/run.sh \
    --image /outputs/reference.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/skyreels_vace/sample.mp4
```

The runner downloads the [checkpoint and companion weights](../../../models/skyreels_v2_vace_q3_k_s/config.json)
from Hugging Face. The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the 15 frozen image–prompt pairs and computes the ten-dimension mean.
The aligned run scored **0.743135** on C500 and **0.742829** on A100 with the
same CPU scorer.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_vace_q3_k_s
```
