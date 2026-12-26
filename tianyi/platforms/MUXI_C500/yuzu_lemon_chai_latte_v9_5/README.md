# Yuzu Lemon Chai Latte v9.5

Yuzu Lemon Chai Latte v9.5 is a Stable Diffusion 1.5 checkpoint for text-to-image generation. The shared loader downloads the author's pruned weights from Hugging Face and loads the checkpoint's own text encoder, UNet and VAE. [Published checkpoint](https://huggingface.co/thiros/YuzuLemonTea/blob/77a62ead3dc9cc4ce2eba10452c22b89b9ec7e2d/YuzuLemonChaiLatte_v9.5-pruned.safetensors)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/yuzu_lemon_chai_latte_v9_5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval runs at 512 × 512 with FP16 text encoding and denoising, FP32 VAE decoding, 50 PNDM steps, guidance 7.5 and CPU seeds 42–141 on both platforms. With the same scorer, the 100 archived images scored 0.70625 on C500 and 0.6875 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model yuzu_lemon_chai_latte_v9_5
```
