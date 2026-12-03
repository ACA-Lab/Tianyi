# Remade Fire

Apply all 400 adapter pairs on CPU before the native Wan2.1 T2V 14B transformer is sharded over two A100s. The run used CPU T5 and BF16 PyTorch scaled dot-product attention. [Adapter](https://huggingface.co/Remade-AI/Fire/tree/f3a00d5ff02888ab7a7461066670ffdcba06ca8d) · [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
GPU_ID=0,1 bash tianyi/models/remade_fire/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/remade_fire/sample.mp4
```

Run `M001706-vbench15-20261124` used 12 UniPC steps, guidance 6 and shift 5 to generate nine frames at 480 × 320 and 8 fps. Each frozen prompt was passed verbatim. All 15 videos decoded, with seeds 42–56 and one sample per prompt. Eleven dimensions used the fixture’s assigned labels, and the five additional dimensions covered all 15 videos. The equal-weight macro mean for this short-video proxy was **0.6064475084843826**. [Generation settings](config.json) · [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model remade_fire
```
