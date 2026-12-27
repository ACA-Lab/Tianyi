# AnyFlow Wan 14B on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers) from Hugging Face. The text encoder, transformer and tiled VAE run on the NPU in turn.

```bash
bash tianyi/platforms/Ascend_910B/anyflow_wan_14b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

The [VBench proxy](../../../../evaluation/vbench_t2v/) scores 15 clips of 81 frames at 832 × 480 and 16 fps.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model anyflow_wan_14b
```
