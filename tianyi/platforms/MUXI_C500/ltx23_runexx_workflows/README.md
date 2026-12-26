# RuneXX LTX-2.3 Workflows on MetaX C500

The [RuneXX Basic I2V workflow](https://huggingface.co/RuneXX/LTX-2.3-Workflows/blob/2b38e089a3bda031c3903970f888074fc9b4b7e9/LTX-2.3_-_I2V_T2V_Basic_for_checkpoint_models.json)
turns a reference image into a short video with audio. It uses eight steps
for generation and three more after 2× spatial upscaling. The graph requests
832 × 480. The encoded videos contain 25 frames at 832 × 448 and 24 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[LTX-2.3 22B Dev](https://huggingface.co/Lightricks/LTX-2.3/blob/c1521179de480464f366a98a9d9b2acc4cc097b9/ltx-2.3-22b-dev.safetensors)
and the [LoRA, upscaler and text encoder](../../../models/ltx23_runexx_workflows/config.json)
from Hugging Face.

Example input · [bear.jpg](../../../models/ltx23_runexx_workflows/bear.jpg)

```bash
bash tianyi/platforms/MUXI_C500/ltx23_runexx_workflows/run.sh \
  --image /workspace/tianyi/models/ltx23_runexx_workflows/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx23_runexx_workflows/sample.mp4
```

## Evaluation

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_runexx_workflows
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses 15 frozen image–prompt pairs and computes the mean of ten dimensions.
With FFmpeg 7.0.2 on both platforms, the same CPU scorer gave **0.826439**
on C500 and **0.844137** on A100.
