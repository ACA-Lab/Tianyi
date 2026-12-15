# CausVid on MetaX C500

[CausVid](https://github.com/tianweiy/CausVid/tree/adb6a5ecd07666b4d0290042915c8406e6d5ce22)
generates video autoregressively with Wan 2.1 components. The three-step
sampler runs in BF16 and produces 81 frames at 832 × 480 and 16 fps.
C500 uses the [A100 inference code](../../../models/causvid/infer.py) with
A100-compatible random sampling enabled before PyTorch starts.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The first run downloads the [autoregressive checkpoint](https://huggingface.co/tianweiy/CausVid)
and [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/causvid/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/causvid/sample.mp4
```

## Evaluation

Generate one clip per [VBench prompt](../../../../evaluation/vbench_t2v/README.md)
with seeds 42–56. The CPU scorer reports the mean of the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model causvid
```
