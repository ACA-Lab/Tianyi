# Potat1 on C500

[Potat1](https://huggingface.co/camenduru/potat1) generates short videos from text using a 3D UNet, a CLIP text encoder and a VAE. All three run in FP16. The C500 adapter uses eager attention in CLIP to preserve the causal mask.

```sh
bash tianyi/platforms/MUXI_C500/potat1/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/potat1/swimmer.mp4
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) runs 15 prompts with 30 DDIM steps and guidance 8. Each video has 12 frames at 576 × 320 and 4 fps. The 16-dimension mean was **0.738382** on C500 and **0.735506** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model potat1
```
