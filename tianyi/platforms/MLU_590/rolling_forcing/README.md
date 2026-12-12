# RollingForcing on MLU590

[RollingForcing](https://github.com/TencentARC/RollingForcing) generates videos
from text with a sliding window over latent frames. The five-step BF16 sampler
writes 81 frames at 832 × 480 and 16 fps. The network runs on MLU590 with
Cambricon FlashAttention 2. Rotary and time embeddings and the flow-to-x0
conversion use the CPU to preserve the author's double precision.

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
from the repository root. The first run downloads the [DMD checkpoint](https://huggingface.co/TencentARC/RollingForcing)
and [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).
Tencent licenses RollingForcing for academic use.

```sh
bash tianyi/platforms/MLU_590/rolling_forcing/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/rolling-forcing.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) runs each of the 15
prompts in a fresh process and scores 16 dimensions. The scores are in
`outputs/rolling_forcing/vbench-t2v15-mlu590/vbench_metrics.json`.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model rolling_forcing
```
