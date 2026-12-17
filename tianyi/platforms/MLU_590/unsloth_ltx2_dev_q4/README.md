# Unsloth LTX-2 Dev Q4_K_M on MLU590

[Unsloth LTX-2](https://huggingface.co/unsloth/LTX-2-GGUF/tree/f6212950c786257ed92509ff725d025d323bb4b8) generates a video with synchronized audio from text. The [A100 workflow](../../../models/unsloth_ltx2_dev_q4/workflow.json) uses mixed FP4 Gemma and loads 34 audio and video connector tensors from Unsloth’s separate checkpoint.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [pinned files](../../../models/unsloth_ltx2_dev_q4/config.json) from Hugging Face. Both platforms use 30 Euler ancestral CFG++ steps and guidance 4. The output is a 33-frame MP4 at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/MLU_590/unsloth_ltx2_dev_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/unsloth_ltx2_dev_q4/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video stream for 15 prompts with seeds 42–56. The mean over 16 dimensions was **0.640180** on MLU590 and **0.656782** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model unsloth_ltx2_dev_q4
```
