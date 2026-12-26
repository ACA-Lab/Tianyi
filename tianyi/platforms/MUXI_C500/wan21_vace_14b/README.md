# Wan2.1 VACE 14B on C500

[Wan2.1 VACE](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers) generates video from a prompt and a single RGB reference. TorchAO quantizes the transformer weights to INT8 in groups of 128. The C500 adapter supports CPU offload for these weights while keeping BF16 activations and an FP32 VAE.

Example input · [bear.jpg](../../../models/wan21_vace_14b/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_vace_14b/run.sh \
  --image /workspace/tianyi/models/wan21_vace_14b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_vace_14b/sample.mp4
```

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs, 50 UniPC steps and guidance 5. Each clip contains 81 frames at 832 × 480 and 16 fps. The mean over ten dimensions was **0.778800** on C500 and **0.780694** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_vace_14b
```
