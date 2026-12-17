# QuantStack LTX-2 Dev Q8_0 on MLU590

[QuantStack LTX-2](https://huggingface.co/QuantStack/LTX-2-GGUF/tree/5385da77a13d2bcff6bfb3a4c201a4378b6e59f1) generates video and audio from a text prompt. The [A100 workflow](../../../models/quantstack_ltx2_dev_q8/workflow.json) uses mixed FP4 Gemma for text and restores 34 missing connector tensors from the FP8 base checkpoint. On MLU590, the text projection runs in ten BF16 blocks with FP32 accumulation.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [pinned weights](../../../models/quantstack_ltx2_dev_q8/config.json) from Hugging Face. It uses 30 Euler ancestral CFG++ steps and guidance 4 to generate 33 frames at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/MLU_590/quantstack_ltx2_dev_q8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/quantstack_ltx2_dev_q8/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video stream for 15 prompts with seeds 42–56. The mean over 16 dimensions was **0.687882** on MLU590 and **0.671444** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model quantstack_ltx2_dev_q8
```
