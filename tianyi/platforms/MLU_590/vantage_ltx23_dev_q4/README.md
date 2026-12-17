# Vantage LTX-2.3 Dev Q4_K_M on MLU590

[Vantage LTX-2.3](https://huggingface.co/vantagewithai/LTX-2.3-GGUF/tree/7371ca392c9cb0f12638c898f0c515db72979cea) generates a short video with synchronized audio from text. The GGUF file contains the complete transformer. The [A100 workflow](../../../models/vantage_ltx23_dev_q4/workflow.json) uses Gemma to encode the prompt and the LTX-2.3 Dev checkpoint for text projection and decoding.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [three pinned files](../../../models/vantage_ltx23_dev_q4/config.json) from Hugging Face. With 30 Euler ancestral CFG++ steps and guidance 4, the workflow produces 33 frames at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/MLU_590/vantage_ltx23_dev_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vantage_ltx23_dev_q4/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video stream for 15 prompts with seeds 42–56. The mean over 16 dimensions was **0.610659** on MLU590 and **0.617476** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model vantage_ltx23_dev_q4
```
