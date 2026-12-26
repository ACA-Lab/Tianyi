# Wan2.1 I2V 480P Q4_K_M on MLU590

This Wan2.1 release uses a Q4_K_M GGUF checkpoint to animate a reference image with a text prompt. The shared image downloads the weights from Hugging Face and runs the ComfyUI graph with 30 UniPC steps and guidance 5. Long self-attention uses contiguous inputs and native fused SDPA on MLU590. [Checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf/tree/b4b6b3b3f0f64975fb33b1d5d1a46ca24e065f03) · [Workflow](../../../models/wan21_i2v_480p_q4_k_m/workflow.json)

## Inference

The runner generates an 832 × 480 MP4 with 49 frames at 16 fps.

Example input · [bear.jpg](../../../models/wan21_i2v_480p_q4_k_m/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan21_i2v_480p_q4_k_m/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_480p_q4_k_m/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_480p_q4_k_m/sample.mp4
```

## Evaluation

The evaluator downloads the 15 fixed VBench I2V reference images, checks that all 49 frames decode, and scores ten dimensions on MLU. The archived mean was **0.779057**. [VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_480p_q4_k_m
```
