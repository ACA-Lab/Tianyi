# CineScale 1.3B T2V

The frozen A100 run applied the CineScale LoRA to Wan 2.1 1.3B in BF16. It generated one 1920 × 1088, 17-frame clip per prompt at 15 fps, with 50 steps and NTK scaling `[1, 20, 20]`. [Author source](https://github.com/Eyeline-Labs/CineScale/tree/01d0dcb91c6acc300714878f3d02d3d3cc83485b) · [Checkpoint](https://huggingface.co/Eyeline-Labs/CineScale/tree/a23c31a77922c98c2266374a72252481400b67b6) · [Sampling configuration](config.json)

```bash
bash tianyi/models/cinescale_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42
python3 evaluation/vbench_t2v/evaluate.py --model cinescale_1_3b
```

The archived 15-video VBench proxy score is **0.6435900257**. The mean covers 16 dimensions and includes the archived clips with color artifacts.
