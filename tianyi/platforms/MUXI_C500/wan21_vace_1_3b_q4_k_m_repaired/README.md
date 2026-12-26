# Wan2.1 VACE 1.3B Q4_K_M on MetaX C500

Wan2.1 VACE animates a reference image using a text prompt. Both launchers use
20 UniPC steps, guidance 5 and the same repaired GGUF. The first run downloads
the [published GGUF](https://huggingface.co/samuelchristlie/Wan2.1-VACE-1.3B-GGUF/tree/839f67aa27bb81ce7f0dc6005132d32df64e14df)
and restores its missing VACE patch embedding from the
[original Wan checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the repository root.

Example input · [bear.jpg](../../../models/wan21_vace_1_3b_q4_k_m_repaired/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_vace_1_3b_q4_k_m_repaired/run.sh \
  --image /workspace/tianyi/models/wan21_vace_1_3b_q4_k_m_repaired/bear.jpg \
  --prompt 'a bear catching a fish' \
  --seed 42 --output /outputs/wan21_vace_1_3b_q4_k_m_repaired/sample.mp4
```

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
downloads the 15 official condition images and evaluates the 53-frame
outputs at 832 × 480 and 16 fps. The CPU evaluator reports the mean of ten
dimensions under the archived 53-frame proxy metric.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_vace_1_3b_q4_k_m_repaired
```
