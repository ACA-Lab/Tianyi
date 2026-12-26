# NOVA D48W1024 OSP480 on MetaX C500

[NOVA](https://huggingface.co/BAAI/nova-d48w1024-osp480/tree/1e66007b8ad15409cb2094950d1c99173a533099)
generates a 33-frame video from a text prompt. The FP16 pipeline samples
nine latent frames with 128 autoregressive steps, 100 DDPM steps and
guidance 5. It writes a 768 × 480 MP4 at 12 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the [A100 checkpoint](../../../models/nova_d48w1024_osp480/config.json)
from Hugging Face.

NOVA uses the [shared sine table](../pyramid_flow_sd3/README.md#inference)
to reproduce the A100 noise draws. If you already have `a100-trig.npz`,
reuse it. Otherwise run this once on an A100.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Copy `a100-trig.npz` into `outputs/` on the C500 host, then run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/nova_d48w1024_osp480/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/nova.mp4
```

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates
15 clips with seeds 42 through 56 and averages 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nova_d48w1024_osp480
```
