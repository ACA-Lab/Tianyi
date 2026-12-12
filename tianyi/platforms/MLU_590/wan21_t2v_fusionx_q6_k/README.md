# Wan2.1 T2V FusionX Q6_K on MLU590

FusionX generates video from text using a Q6_K quantization of Wan2.1 14B.
The [A100 workflow](../../../models/wan21_t2v_fusionx_q6_k/workflow.json) runs
eight UniPC steps with the simple schedule, CFG 1 and shift 1. It generates 81
frames at 1024 × 576 and 16 fps. The script converts the animated WebP to H.264.

## Inference

With the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) built,
run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX-GGUF/tree/b9fdec3189a7a99292ed383edd8f007a61166a97) and its dependencies from Hugging Face.

```bash
tianyi/platforms/MLU_590/wan21_t2v_fusionx_q6_k/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_t2v_fusionx_q6_k.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts
and seeds (42–56) as A100. The mean over 16 dimensions was **0.705191** on
MLU590 and **0.706651** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_t2v_fusionx_q6_k
```
