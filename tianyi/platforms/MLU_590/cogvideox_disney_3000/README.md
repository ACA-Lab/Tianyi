# CogVideoX Disney 3000 on MLU590

Disney 3000 is a style LoRA for CogVideoX-5B. The runner adds `BW_STYLE` to each prompt and applies the unfused adapter at strength 1.0. Inference uses BF16, 50 CogVideoX DDIM steps, dynamic guidance 6, VAE tiling and 49 frames at 512×320 and 8 fps. [Adapter](https://huggingface.co/a-r-r-o-w/cogvideox-disney-adamw-3000-0.0003/tree/9373ed7426939e5af5595a61f6de6b886ddf78b5) · [Base model](https://huggingface.co/zai-org/CogVideoX-5b/tree/8fc5b281006c82b82d34fd2543d2f0ebb4e7e321)

```bash
bash tianyi/platforms/MLU_590/cogvideox_disney_3000/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/cogvideox_disney_3000/sample.mp4
```

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model cogvideox_disney_3000
```

VBench scores 15 generated clips across the 16 original dimensions. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)
