# Sulphur 2 Distilled FP8 on MLU590

Sulphur 2 generates a video and its soundtrack from one prompt. The launcher downloads the [mixed FP8 checkpoint](https://huggingface.co/Civitai/Sulphur-2-distilled-fp8/tree/f5bc33f124af9e93dbdea5f3757f918dd102d53a) and [Gemma 3 encoder](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37/split_files/text_encoders) from Hugging Face.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The [A100 workflow](../../../models/sulphur_2_distilled_fp8/workflow.json) uses eight Euler ancestral CFG++ steps with fixed sigmas and guidance 1. The output contains 65 frames at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/MLU_590/sulphur_2_distilled_fp8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video stream for 15 prompts with seeds 42–56. The mean across 16 dimensions was **0.710659** on MLU590 and **0.703161** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sulphur_2_distilled_fp8
```
