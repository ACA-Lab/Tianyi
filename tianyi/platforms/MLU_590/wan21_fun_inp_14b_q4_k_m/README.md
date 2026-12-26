# Wan2.1 Fun InP 14B Q4_K_M on MLU590

Wan2.1 Fun InP generates video from a reference image and a prompt. This workflow loads the Q4_K_M transformer, FP16 UMT5 and Wan VAE from Hugging Face, then runs 30 UniPC steps with CFG 5 and shift 5. The MLU runner makes the self-attention inputs contiguous so the native fused kernel can use them. [Checkpoint](https://huggingface.co/city96/Wan2.1-Fun-14B-InP-gguf/tree/94fde0756da7443cff5902a610d59645144eaaf6) · [Workflow](../../../models/wan21_fun_inp_14b_q4_k_m/workflow.json)

## Inference

The runner encodes the generated WebP frames as an 832 × 480 MP4 with 49 frames at 16 fps.

Example input · [reference.jpg](../../../models/wan21_fun_inp_14b_q4_k_m/reference.jpg)

```sh
bash tianyi/platforms/MLU_590/wan21_fun_inp_14b_q4_k_m/run.sh \
  --image /workspace/tianyi/models/wan21_fun_inp_14b_q4_k_m/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/wan21_fun_inp_14b_q4_k_m/sample.mp4
```

## Evaluation

The evaluator uses the 15 fixed VBench I2V references and the same TorchVision resize behavior as the archived run. The historical mean was **0.742267** across ten dimensions for this 49-frame Q4_K_M variant. [VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_fun_inp_14b_q4_k_m
```
