# LTX 2.3 Distilled Q6_K on MLU590

This [ComfyUI workflow](../../../models/ltx_distilled_gguf/workflow.json) generates audio and 121 video frames at 768 × 512 and 24 fps. It uses the [Q6_K transformer](https://huggingface.co/Abiray/LTX-2.3-22B-DISTILLED-1.1-GGUF/tree/4210fd6e7f91c71b7e1eb9d4feba9e4fda240df4), Gemma for text and the LTX 2.3 distilled checkpoint for the decoders and text projection.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the seven noise draws between sampling steps. The launcher downloads the [three pinned files](../../../models/ltx_distilled_gguf/config.json) from Hugging Face. Both platforms use eight Euler ancestral CFG++ steps, the same sigma schedule and guidance 1.

```sh
bash tianyi/platforms/MLU_590/ltx_distilled_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_distilled_gguf/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos with seeds 42–56. The mean across 16 dimensions was **0.618496** on MLU590 and **0.644847** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx_distilled_gguf
```
