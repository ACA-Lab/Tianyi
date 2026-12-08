# Hotshot-XL on MetaX C500

Hotshot-XL (M000828) is an SDXL-based text-to-video model that produces eight frames at 672 × 384 and 8 fps. The shared inference path uses 30 Euler Ancestral steps, guidance 7.5 and a CPU-seeded generator. The denoiser runs in FP16 and the VAE decodes in FP32. [Weights](https://huggingface.co/hotshotco/Hotshot-XL/tree/300d6a691ab6d62e74348f2e0d430e6d82ee2864) · [Author pipeline](https://github.com/hotshotco/Hotshot-XL/tree/cc01f7f82acff985a45f6214152c4a0ba033759f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) to generate a clip or run the 15-prompt VBench test.

```sh
bash tianyi/platforms/MUXI_C500/hotshot_xl/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hotshot_xl
```

On the same 15 prompts, VBench averaged **0.643948** on C500 and **0.615767** on A100 across all 16 dimensions. [Evaluation](../../../../evaluation/vbench_t2v)
