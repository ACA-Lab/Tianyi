# Wan2.1 I2V 14B (LightX2V)

LightX2V runs the BF16 Wan2.1 checkpoint with block offload and PyTorch SDPA. The A100 settings were 50 steps, guidance 5, shift 5 and 81 frames at 16 fps. The sampler fits the reference aspect ratio to a 480 × 832 area budget. The 15 square references produced 624 × 624 frames, encoded with the native FFmpeg writer. [Checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279) · [LightX2V](https://github.com/ModelTC/LightX2V/tree/8a97c7591d7252ef491392e83e1eb18617ac9368)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_lightx2v_i2v_14b/run.sh --image /workspace/tianyi/models/wan21_lightx2v_i2v_14b/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_lightx2v_i2v_14b/sample.mp4
```

All 15 videos from `M002193-i2v-12` decoded successfully. The mean over the 10 VBench dimensions was **0.80281**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_lightx2v_i2v_14b
```
