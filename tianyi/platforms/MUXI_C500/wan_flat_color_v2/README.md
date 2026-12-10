# Wan Flat Color V2 on MetaX C500

Wan Flat Color V2 adapts Wan2.1 T2V 14B for flat-color animation. The launcher
prepends `flat color, no lineart ` to each prompt and merges the LoRA on CPU.
It generates nine frames at 480 × 320 and 8 fps, using 12 UniPC steps,
guidance 5 and shift 5. The BF16 transformer uses layer-wise CPU offload
with one C500.

With the shared image and an allocated render node, run from the repository
root. The launcher downloads the public weights.
[Adapter](https://huggingface.co/motimalu/wan-flat-color-v2/tree/1dfba6440282ec13b96b4750ea83db098e836de7) · [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
tianyi/platforms/MUXI_C500/wan_flat_color_v2/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/wan_flat_color_v2/sample.mp4
```

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_flat_color_v2
```

The evaluator generates one clip per frozen VBench prompt and scores the
16 T2V dimensions on CPU. [Evaluation](../../../../evaluation/vbench_t2v/README.md)
