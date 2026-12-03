# QuantStack LTX-2 Dev Q8_0

The transformer omits 34 audio and video connector tensors. The workflow restores them from the FP8 LTX-2 base checkpoint. The measured run used mixed FP4 Gemma in place of the publisher workflow’s FP8 text encoder. [Publisher weights](https://huggingface.co/QuantStack/LTX-2-GGUF/tree/5385da77a13d2bcff6bfb3a4c201a4378b6e59f1) · [Workflow](workflow.json)

```sh
bash tianyi/models/quantstack_ltx2_dev_q8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/quantstack_ltx2_dev_q8/sample.mp4
```

Run `M001632-ltx2-gguf-i2v15-20261125` generated 15 audio-video samples from frozen text prompts. Each has 33 frames at 576 × 320 and 24 fps. The **video-only** mean across 16 VBench dimensions was **0.671444**. The prompts supply no reference images, and the benchmark scores the visual stream. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model quantstack_ltx2_dev_q8
```
