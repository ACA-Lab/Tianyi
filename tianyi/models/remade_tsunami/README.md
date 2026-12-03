# Remade Tsunami

Apply all 400 adapter pairs on CPU before the native Wan2.1 T2V 14B transformer is sharded over two A100s. The run used CPU T5 and BF16 PyTorch scaled dot-product attention. [Adapter](https://huggingface.co/Remade-AI/Tsunami/tree/b95d8906dc325f4c1b19593cad5ff130a861afc7) · [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
GPU_ID=0,1 bash tianyi/models/remade_tsunami/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/remade_tsunami/sample.mp4
```

Run `M001723-t2v15-20261124` used 12 UniPC steps, guidance 6 and shift 5 to generate nine frames at 480 × 320 and 8 fps. Each frozen prompt was passed verbatim. All 15 videos decoded, with seeds 42–56 and one sample per prompt. Each of the 16 dimensions covered one or two videos. The equal-weight macro mean for this short-video proxy was **0.6136695802589952**. [Generation settings](config.json) · [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model remade_tsunami
```
