# VDO Hotshot-XL on MetaX C500

[VDO Hotshot-XL](https://huggingface.co/vdo/Hotshot-XL) generates a one-second
video from a text prompt. The [Hotshot pipeline](https://github.com/hotshotco/Hotshot-XL/tree/cc01f7f82acff985a45f6214152c4a0ba033759f)
uses 30 Euler ancestral steps, guidance 5 and a CPU generator. Each clip has
eight 672 × 384 frames at 8 fps.

## Inference

[Build the shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE` to the
assigned render node. The first run downloads the FP16 checkpoint from Hugging Face.
C500 uses FP32 for attention and MLP calculations in the second text encoder
and for accumulation in the first UNet convolution.

```sh
bash tianyi/platforms/MUXI_C500/vdo_hotshot_xl/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with
seeds 42–56, checks the eight decoded frames per clip and averages the 16
dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model vdo_hotshot_xl
```
