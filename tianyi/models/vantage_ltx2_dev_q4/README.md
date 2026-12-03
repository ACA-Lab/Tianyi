# Vantage LTX-2 Dev Q4_K_M

The transformer omits 34 audio and video connector tensors. The workflow restores them from the FP8 LTX-2 base checkpoint. The text encoder uses mixed FP4 Gemma. [Publisher weights](https://huggingface.co/vantagewithai/LTX-2-GGUF/tree/fe7b0ba663a6301f60ef93bda9aefd71130bdc9b) · [Workflow](workflow.json)

```sh
bash tianyi/models/vantage_ltx2_dev_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vantage_ltx2_dev_q4/sample.mp4
```

Run `M002143-ltx2-t2av-vbench15-proxy-20261124` generated 15 audio-video samples from frozen text prompts. Each has 33 frames at 576 × 320 and 24 fps. The **video-only** mean across 16 VBench dimensions was **0.738039**. The prompts supply no reference images, and the benchmark scores the visual stream. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model vantage_ltx2_dev_q4
```
