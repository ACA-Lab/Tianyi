# Vantage LTX-2 Dev Q4_K_M on MLU590

[Vantage LTX-2](https://huggingface.co/vantagewithai/LTX-2-GGUF/tree/fe7b0ba663a6301f60ef93bda9aefd71130bdc9b) generates a 33-frame video with audio from a text prompt. The quantized transformer omits 34 audio and video connector tensors. The [A100 workflow](../../../models/vantage_ltx2_dev_q4/workflow.json) loads them from the FP8 LTX-2 checkpoint.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [pinned weights](../../../models/vantage_ltx2_dev_q4/config.json) from Hugging Face. Both platforms use 30 Euler ancestral CFG++ steps, guidance 4 and the LTXV schedule. The output is a 576 × 320 MP4 at 24 fps.

```sh
bash tianyi/platforms/MLU_590/vantage_ltx2_dev_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vantage_ltx2_dev_q4/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video stream for 15 prompts with seeds 42–56. The mean over 16 dimensions was **0.719133** on MLU590 and **0.738039** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model vantage_ltx2_dev_q4
```
