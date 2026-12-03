# Remade Animal Documentary

Apply all 400 adapter pairs on CPU before the native Wan2.1 T2V 14B transformer is sharded over two A100s. The run used CPU T5 and BF16 PyTorch scaled dot-product attention. [Adapter](https://huggingface.co/Remade-AI/Animal-Documentary/tree/f2d88e445110a08904a916b9c880198127044115) · [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
GPU_ID=0,1 bash tianyi/models/remade_animal_documentary/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/remade_animal_documentary/sample.mp4
```

Run `M001691-t2v-03` used 12 UniPC steps, guidance 6 and shift 5 to generate nine frames at 480 × 320 and 8 fps. The runner prefixed each frozen prompt with `4n1m4l animal documentary, ` and ended the result with one period. The evaluator retained the source annotations. All 15 videos decoded, with seeds 42–56 and one sample per prompt. Each of the 16 dimensions covered one or two videos. The equal-weight macro mean for this short-video proxy was **0.521908053956936**. [Generation settings](config.json) · [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model remade_animal_documentary
```
