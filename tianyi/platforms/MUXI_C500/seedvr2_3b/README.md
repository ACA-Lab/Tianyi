# SeedVR2 3B on MetaX C500

[SeedVR2 3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) restores an image at four times its input resolution in one Euler step. The [shared restoration code](../../../models/seedvr2.py) keeps the transformer weights in FP32 and uses BF16 autocast, guidance 1 and PyTorch scaled dot-product attention.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The image includes the [author’s code and text embeddings](https://github.com/ByteDance-Seed/SeedVR). The first run downloads the 3B checkpoint and video VAE from Hugging Face.

The launcher starts one worker on the selected device.

Example input · [bench-128.png](../../../models/seedvr2_3b/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/seedvr2_3b/run.sh \
  --image /workspace/tianyi/models/seedvr2_3b/bench-128.png \
  --output /outputs/restored.png --seed 42
```

## Evaluation

[DIV2K](../../../../evaluation/div2k_seedvr/README.md) pairs 100 low-resolution crops with their 64 × 64 references. Each image uses its own seed from 42 through 141. The evaluator reports mean RGB PSNR and SSIM.

```sh
python3 -m evaluation.div2k_seedvr.evaluate_MUXIC500 --model seedvr2_3b
```
