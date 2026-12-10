# InstantX CSGO 4/32

The A100 run used the 4-content/32-style adapter on SDXL with the tile ControlNet and BigG encoder. The text-driven route uses a blank content image, FP16, 50 steps and CFG 10 at 1024 × 1024. The loader restores both the adapter and its trained ControlNet weights. [Author code](https://github.com/instantX-research/CSGO/tree/fefec09cf680d9796b92a64282ceb12501b9f977) · [Weights](https://huggingface.co/InstantX/CSGO/tree/e45bee79a03704a0a210551fde2d1d84c0007dd2)

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/instantx_csgo/run.sh --image /workspace/tianyi/models/instantx_csgo/bench.jpg \
    --prompt 'a photo of a bench' --output /outputs/bench.png
python3 evaluation/geneval/evaluate.py --model instantx_csgo
```

GenEval100 uses the author's `img_1.png` style reference for all 100 prompts. The archived score was **0.08125** for prompt adherence under that reference. [GenEval protocol](../../../evaluation/geneval/README.md)
