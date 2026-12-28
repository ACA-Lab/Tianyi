# Vista4D on Ascend 910B

Reshoot a 49-frame clip with [Vista4D](https://huggingface.co/Eyeline-Labs/Vista4D)
and [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) on one NPU.

```sh
tianyi/platforms/Ascend_910B/vista4d/run.sh \
  --metadata /outputs/dataset/metadata.csv --camera-dir /outputs/dataset/cameras \
  --reconstruction-dir /outputs/dataset/recon_and_seg --output-dir /outputs
python3 -m evaluation.vista4d_camera.evaluate_ascend910b
```

The evaluation downloads [15 camera paths](https://huggingface.co/datasets/Eyeline-Labs/Vista4D-Eval-Data)
and their reconstructions. Mean CLIP cosine was **0.279005** (A100 **0.278010**).
CPU rendering can vary between runs when several points project onto one pixel.
