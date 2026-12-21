# Wan2.1 T2V 14B Q3_K_M on MetaX C500

Wan2.1 (M000374) turns a text prompt into a 49-frame video at 832 × 480 and 16 fps.
This version uses the [Q3_K_M transformer](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf)
with the [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1).
ComfyUI loads the text encoder in FP16 and the VAE in BF16.
The [A100 workflow](../../../models/wan21_t2v_14b_q3_k_m/workflow.json) runs
30 UniPC steps with the simple schedule, CFG 5 and shift 5 on both platforms.

## Inference

[Build the shared image and select one GPU](../README.md#setup).
The first run downloads the three checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/wan21_t2v_14b_q3_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses seeds 42–56 for
the 15 fixed prompts and averages the scores of all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_14b_q3_k_m
```
