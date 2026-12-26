# e621 Rising v3 on MetaX C500

[e621 Rising v3](https://huggingface.co/hearmeneigh/e621-rising-v3/tree/7183029e206e39868883d42ea279b8b2b23047d3) generates illustrated characters from text with SDXL. The [A100 preset](../../../models/e621_rising_v3/config.json) runs in FP16 at 512 × 512 with 50 Euler steps, guidance 7.5 and an empty negative prompt.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the checkpoint from Hugging Face.

~~~sh
bash tianyi/platforms/MUXI_C500/e621_rising_v3/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/e621_rising_v3/bench.png
~~~

C500 rounds the residual blocks’ GroupNorm statistics to FP16 before the FP32 affine step. The U-Net adds the bias after each 3 × 3 convolution in FP16.

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) generates one image per prompt using CPU seeds 42 through 141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model e621_rising_v3
~~~
