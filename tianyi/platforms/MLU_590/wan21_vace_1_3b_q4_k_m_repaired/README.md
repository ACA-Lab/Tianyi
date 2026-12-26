# Wan2.1 VACE 1.3B Q4_K_M on MLU590

Wan2.1 VACE animates a reference image from a text prompt. The first run downloads the quantized checkpoint and restores its missing VACE embedding from the native model. The runner checks the repaired GGUF against the archived SHA-256 and caches it. [Quantized checkpoint](https://huggingface.co/samuelchristlie/Wan2.1-VACE-1.3B-GGUF/tree/839f67aa27bb81ce7f0dc6005132d32df64e14df) · [Native checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4)

## Inference

From the repository root, put a reference image at `outputs/wan21_vace_1_3b_q4_k_m_repaired/reference.jpg`. The graph runs 20 UniPC steps with guidance 5 and encodes the resulting 53 frames at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan21_vace_1_3b_q4_k_m_repaired/run.sh \
  --image /outputs/wan21_vace_1_3b_q4_k_m_repaired/reference.jpg \
  --prompt 'A brown bear walks through a stream.' \
  --seed 42 --output /outputs/wan21_vace_1_3b_q4_k_m_repaired/sample.mp4
```

## Evaluation

The evaluator scores the 15 fixed VBench I2V clips over ten dimensions and checks that every clip decodes to 53 frames. The archived MLU590 mean was **0.694951**. [VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_vace_1_3b_q4_k_m_repaired
```
