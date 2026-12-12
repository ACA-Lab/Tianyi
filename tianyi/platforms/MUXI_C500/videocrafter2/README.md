# VideoCrafter2 on MetaX C500

[VideoCrafter2](https://github.com/AILab-CVC/VideoCrafter/tree/f6c7f7f28f71d3069a9ee0e002d2f4b019eb78f6)
turns a short description into a 16-frame video. The C500 shares the
[A100 sampler and settings](../../../models/videocrafter2/config.json).
It runs in FP32 at 512 × 320 with 50 DDIM steps, eta 1 and guidance 12.
The model uses a conditioning rate of 28 fps and saves H.264 clips at 10 fps.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run
downloads the [checkpoint](https://huggingface.co/VideoCrafter/VideoCrafter2/tree/7b4079838622fcba3fc2c9575210df3ed1cb8d69)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/videocrafter2/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
generates one clip per prompt for 15 prompts with seeds 42–56. It computes
the mean of 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model videocrafter2
```
