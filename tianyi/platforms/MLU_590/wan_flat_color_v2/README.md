# Wan Flat Color V2

Wan Flat Color V2 adds a flat-color animation style to [Wan2.1 T2V 14B][base]. The launcher downloads both checkpoints and merges the [adapter][lora] on CPU before loading the transformer onto MLU590. It generates nine frames at 480 × 320 and 8 fps using 12 UniPC steps.

```bash
tianyi/platforms/MLU_590/wan_flat_color_v2/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/flat-color.mp4
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/) uses the frozen 15 prompts and reports the mean of all 16 dimensions.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan_flat_color_v2
```

[base]: https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4
[lora]: https://huggingface.co/motimalu/wan-flat-color-v2/tree/1dfba6440282ec13b96b4750ea83db098e836de7
