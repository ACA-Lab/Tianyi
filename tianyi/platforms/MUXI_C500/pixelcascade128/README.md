# PixelCascade128 v0.1 on MetaX C500

PixelCascade128 applies a [pixel-art LoRA](https://huggingface.co/nerijs/pixelcascade128-v0.1/tree/bf52ed230987437b45ba4f3da8390c091d1cf877)
to the Stable Cascade prior and its text encoder. It downloads the
[prior](https://modelscope.cn/models/stabilityai/stable-cascade-prior) and
[decoder](https://modelscope.cn/models/stabilityai/stable-cascade) from
ModelScope. The prior uses 20 steps and guidance 4. The decoder uses 10 steps
and guidance 0. The C500 runner keeps BF16 model weights and uses FP32
accumulation for one Stage C convolution before returning BF16 activations.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render
node. From the repository root, run the inference and evaluation commands below.

```bash
bash tianyi/platforms/MUXI_C500/pixelcascade128/run.sh \
  --prompt 'pixel art, a cute corgi' --seed 42 --output /outputs/corgi.png
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelcascade128
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) generates
one image for each of the 100 prompts using seeds 42–141.
