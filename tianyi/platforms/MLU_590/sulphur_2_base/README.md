# Sulphur 2 Base on MLU590

Sulphur 2 Base generates a video and its soundtrack from a text prompt.
The [A100 workflow](../../../models/sulphur_2_base/workflow.json) runs eight Euler
ancestral CFG++ steps, doubles the latent resolution and refines the result
with three LCM steps. The first stage uses the requested seed. The second uses 42.

## Inference

Run from the repository root. The first run downloads the
[FP8 checkpoint and LoRA](https://huggingface.co/SulphurAI/Sulphur-2-base/tree/65587bbb38c700622f9434a16e732c8b280c115e),
the [upscaler](https://huggingface.co/Lightricks/LTX-2.3) and the
[Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2).
The transformer runs in BF16 on MLU590. Both platforms decode video and audio
on the CPU. The MP4 contains 241 frames at 1344 × 768 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/sulphur_2_base/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur_2_base/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with first-stage seeds 42–56
and averages 16 dimensions. As on A100, the background judge encodes one frame at
a time. The color judge pairs each caption with the label of its detection box.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sulphur_2_base
```
