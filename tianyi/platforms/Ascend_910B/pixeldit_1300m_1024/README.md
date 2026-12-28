# PixelDiT-1300M-1024px on Ascend 910B

The runner downloads [PixelDiT](https://huggingface.co/nvidia/PixelDiT-1300M-1024px) and [Gemma 2](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it). It uses 50 Flow DPM-Solver steps with guidance 2.75. NVIDIA limits the [source code](https://github.com/NVlabs/PixelDiT/blob/41f73006ae532b0b41fee72b181dc22891a5a01a/LICENSE) to research and evaluation.

```bash
tianyi/platforms/Ascend_910B/pixeldit_1300m_1024/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/). As on A100, the sampler writes JPEG and the scorer reads its decoded pixels as RGB PNG.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pixeldit_1300m_1024
```
