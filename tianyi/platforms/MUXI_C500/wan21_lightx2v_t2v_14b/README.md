# Wan2.1 T2V 14B with LightX2V on MetaX C500

Wan2.1 turns a text prompt into an 832 × 480 video with 81 frames at 16 fps.
LightX2V uses BF16, PyTorch SDPA and block offloading. The C500 entry point
uses PyTorch for Wan’s scale and shift and shares the A100 sampler with
50 steps, guidance 5 and shift 5.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your card’s render node. The first run downloads
the [Wan2.1 checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)
from Hugging Face. From the repository root, run

```sh
bash tianyi/platforms/MUXI_C500/wan21_lightx2v_t2v_14b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/wan21_lightx2v_t2v_14b/sample.mp4
```

The [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
generates one clip for each of the 15 fixed prompts and scores all 16
dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_lightx2v_t2v_14b
```
