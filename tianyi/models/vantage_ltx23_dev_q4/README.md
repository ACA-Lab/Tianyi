# Vantage LTX-2.3 Dev Q4_K_M

The complete quantized transformer loads directly through the native GGUF node. The LTX-2.3 development checkpoint provides the VAEs and text projection. The text encoder uses mixed FP4 Gemma. [Publisher weights](https://huggingface.co/vantagewithai/LTX-2.3-GGUF/tree/7371ca392c9cb0f12638c898f0c515db72979cea) · [Workflow](workflow.json)

```sh
bash tianyi/models/vantage_ltx23_dev_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vantage_ltx23_dev_q4/sample.mp4
```

Run `M002144-ltx23-t2av-vbench15-proxy-20261125` generated 15 audio-video samples from frozen text prompts. Each has 33 frames at 576 × 320 and 24 fps. The **video-only** mean across 16 VBench dimensions was **0.617476**. The prompts supply no reference images, and the benchmark scores the visual stream. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model vantage_ltx23_dev_q4
```
