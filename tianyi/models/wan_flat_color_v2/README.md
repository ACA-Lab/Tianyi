# Wan Flat Color V2

This adapter gives Wan2.1 T2V 14B a flat-color animation style. The inference script prepends `flat color, no lineart`, merges all 400 LoRA pairs on CPU, then shards the transformer across two A100s. [Adapter](https://huggingface.co/motimalu/wan-flat-color-v2/tree/1dfba6440282ec13b96b4750ea83db098e836de7) · [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
bash tianyi/models/wan_flat_color_v2/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan_flat_color_v2/sample.mp4
```

Run `M001299-t2v-34` used 12 UniPC steps, guidance 5 and shift 5. Each of the 15 prompts generated nine frames at 480 × 320 and 8 fps. All clips decoded, and the mean over the 16 VBench dimensions was **0.577946**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan_flat_color_v2
```
