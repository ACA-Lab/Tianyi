# Remade Cyberpunk

Generate with native Wan2.1 T2V 14B using two A100s, FSDP, a CPU text encoder and BF16 scaled dot-product attention. The runner merged the 400 text-to-video LoRA pairs. The remaining 80 pairs target image-only layers absent from the text-to-video transformer. [Adapter](https://huggingface.co/Remade-AI/Cyberpunk/tree/440b9ee2baed1c37585a542b9590e1192686752c) · [Base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
GPU_ID=0,1 bash tianyi/models/remade_cyberpunk/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/remade_cyberpunk/sample.mp4
```

Run `M001698-cyberpunk-t2v15-20261125` used 12 UniPC steps, guidance 6 and shift 5 to produce 33 frames at 480 × 320 and 8 fps. Each of the 15 frozen prompts was used verbatim with seeds 42–56. All clips decoded. The 16-dimension VBench proxy mean was **0.6831497954137788**. The beach and super-slow-motion samples showed horizontal banding. [Generation settings](config.json) · [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model remade_cyberpunk
```
