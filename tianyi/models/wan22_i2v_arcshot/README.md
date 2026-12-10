# Wan2.2 I2V Arcshot LoRA

Generate a camera arc with the rank-16 high-noise Arcshot adapter from a collection of nine camera LoRAs. The A100 run applied this adapter at strength 0.8 across 400 high-noise transformer targets. It used the BF16 native Wan2.2 I2V experts, FP16 UMT5, tiled VAE conditioning (256 × 256 with 64-pixel overlap), 40 Euler steps split at 20, CFG 3.5 and shift 8. It produced 480 × 480 clips with 33 frames at 16 fps. [Selected adapter](https://huggingface.co/wangkanai/wan22-fp16-i2v-loras/blob/1dba40bd61be9efac20cafa5b32e9f232bc32eef/loras/wan/wan22-camera-arcshot-rank16-v2-high.safetensors) · [Base checkpoint](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_i2v_arcshot/run.sh --image /workspace/tianyi/models/wan22_i2v_arcshot/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan22_i2v_arcshot/sample.mp4
```

Run `M002218-vbenchi2v15-20261124` decoded all 15 videos. The ten-dimension VBench I2V mean was **0.848701** for this adapter in the 33-frame, one-sample-per-prompt proxy. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_i2v_arcshot
```
