# Wan2.1 T2V 14B (LightX2V)

LightX2V runs the BF16 Wan2.1 checkpoint with block offload and PyTorch SDPA. The A100 settings were 50 steps, guidance 5, shift 5 and 81 frames at 16 fps. The text-to-video sampler writes 832 × 480 video directly through LightX2V. [Checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4) · [LightX2V](https://github.com/ModelTC/LightX2V/tree/8a97c7591d7252ef491392e83e1eb18617ac9368)

```sh
bash tianyi/models/wan21_lightx2v_t2v_14b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_lightx2v_t2v_14b/sample.mp4
```

All 15 videos from `M002199-t2v-48` decoded successfully. The mean over the 16 VBench dimensions was **0.697180**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_lightx2v_t2v_14b
```
