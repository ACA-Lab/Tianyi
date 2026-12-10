# Wan2.1 VACE 1.3B Q4_K_M with the restored VACE embedding

The published Q4_K_M file omits `vace_patch_embedding.weight`. The evaluated checkpoint restores that learned tensor from the pinned native Wan-AI 1.3B release. On first use the runner reads the 1,179,648-byte BF16 tensor from the cached donor or the public checkpoint, widens its values exactly to FP32 and appends it to a separate GGUF. The recorded SHA-256 verifies the rebuilt file before it enters the Torch cache. [Original GGUF](https://huggingface.co/samuelchristlie/Wan2.1-VACE-1.3B-GGUF/tree/839f67aa27bb81ce7f0dc6005132d32df64e14df) · [Native checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4) · [Repair parameters](config.json)

The one-A100 reference-image workflow requests a length of 49. Its original graph decodes the reference latents together with the video latents, yielding 53 frames at 832 × 480 and 16 fps. It uses 20 UniPC steps, the simple schedule, shift 5 and guidance scale 5. [Scored workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_vace_1_3b_q4_k_m_repaired/run.sh --image /workspace/tianyi/models/wan21_vace_1_3b_q4_k_m_repaired/bear.jpg --prompt 'a bear catching a fish' --seed 42 --output /outputs/sample.mp4
```

The 15 paired fixtures produced **0.6924348093363635** for `vbench_i2v_macro_mean_10_proxy_repaired_m001770_53f`. This ten-dimension VBench-I2V proxy applies to the repaired checkpoint at 53 frames. The source model has a B1 label and the B2 fixture protocol specifies 16 frames. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_vace_1_3b_q4_k_m_repaired
```
