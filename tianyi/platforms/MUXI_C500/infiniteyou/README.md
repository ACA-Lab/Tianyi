# InfiniteYou on MetaX C500

[InfiniteYou](https://github.com/bytedance/InfiniteYou) generates portraits from
a reference face and a text prompt. This runner uses the same AES Stage 2
checkpoint and BF16 CPU offload as the A100 runner. It generates 864 × 1152
images in 30 steps with guidance 3.5 and InfuseNet scale 1.0.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from
ModelScope and the [adapter and face detector](https://huggingface.co/ByteDance/InfiniteYou)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/infiniteyou/run.sh \
  --prompt "A person wearing a blue jacket in a sunlit street." \
  --seed 42 --output /outputs/portrait.png
```

The command uses the author's example portrait. To use your own image, put
it in `outputs/reference.jpg` and add `--image /outputs/reference.jpg`.

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with the example portrait and seeds 42–141. The evaluator scores the images
on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model infiniteyou
```
