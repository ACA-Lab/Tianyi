# Unsloth LTX-2 Dev Q4_K_M

The transformer omits 34 audio and video connector tensors. The workflow restores them from the publisher’s separate connector checkpoint. The measured run used mixed FP4 Gemma in place of the publisher workflow’s FP8 text encoder. [Publisher weights](https://huggingface.co/unsloth/LTX-2-GGUF/tree/f6212950c786257ed92509ff725d025d323bb4b8) · [Workflow](workflow.json)

```sh
bash tianyi/models/unsloth_ltx2_dev_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/unsloth_ltx2_dev_q4/sample.mp4
```

Run `M002124-ltx2-q4-t2av-proxy15-20261125` generated 15 audio-video samples from frozen text prompts. Each has 33 frames at 576 × 320 and 24 fps. The **video-only** mean across 16 VBench dimensions was **0.656782**. The prompts supply no reference images, and the benchmark scores the visual stream. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model unsloth_ltx2_dev_q4
```
