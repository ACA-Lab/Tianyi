# Yume-I2V-540P on MetaX C500

[Yume](https://github.com/stdstu12/YUME/tree/111c3fab7fb020d1e261a68be6ec78a3fecc8d5b)
animates a still image from a text prompt. The C500 runner shards the BF16
transformer across three cards and keeps T5 on the CPU. It uses the
[A100 sampler settings](../../../models/yume_i2v_540p/config.json) to generate
32 frames at 960 × 544 and 16 fps with 50 Euler steps and guidance 5.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICES` to three comma-separated render nodes on one host. The first run downloads
the [checkpoint](https://huggingface.co/stdstu123/Yume-I2V-540P/tree/4eb626b3f5c92e65f8b173c571b760a9ca7b1020)
from Hugging Face.

Example input · [input.jpg](../../../models/yume_i2v_540p/input.jpg)

~~~sh
bash tianyi/platforms/MUXI_C500/yume_i2v_540p/run.sh \
  --image /workspace/tianyi/models/yume_i2v_540p/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/train.mp4
~~~

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/MUXI_C500.md#yume-i2v-540p-on-metax-c500)
uses 15 image and prompt pairs and scores the videos on CPU.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model yume_i2v_540p
~~~
