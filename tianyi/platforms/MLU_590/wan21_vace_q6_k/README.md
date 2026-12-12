# Wan2.1 VACE 14B Q6_K on MLU590

This text-to-video [workflow](../../../models/wan21_vace_q6_k/workflow.json)
uses a Q6_K quantization of Wan2.1 VACE with the CausVid LoRA at strength 0.7.
Four UniPC steps with the simple schedule, CFG 1 and shift 8 produce an MP4
with 81 frames at 1280 × 720 and 16 fps.

## Inference

With the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) built,
run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF/tree/18432c8dcafd3170bc92ba933510b3bad440f3fe) and its dependencies from Hugging Face.

```bash
tianyi/platforms/MLU_590/wan21_vace_q6_k/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_vace_q6_k.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts
and seeds (42–56) as A100. The mean over 16 dimensions was **0.707589** on
MLU590 and **0.710368** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_vace_q6_k
```
