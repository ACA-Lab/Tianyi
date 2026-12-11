# RuneXX LTX-2.3 Workflows on MetaX C500

The Basic I2V workflow turns a reference image into a short video with audio.
It runs LTX-2.3 22B Dev in two stages, using eight steps for generation and
three after spatial upscaling. The archived workflow produced 25 frames at
832 × 448 and 24 fps. Set `MUXI_RENDER_DEVICE` to the allocated render node.

```bash
bash tianyi/platforms/MUXI_C500/ltx23_runexx_workflows/run.sh \
    --image /outputs/reference.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/ltx23_runexx_workflows/sample.mp4
```

Place the input image in the host's `outputs` directory. The runner downloads the
[configured checkpoints](../../../models/ltx23_runexx_workflows/config.json)
from Hugging Face and runs the shared A100 workflow.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_runexx_workflows
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses 15 frozen image–prompt pairs and computes the mean of ten dimensions.
The aligned run scored **0.826439** on C500 and **0.844137** on A100 using the
same CPU scorer.
