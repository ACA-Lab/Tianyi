# Arcane Jinx LTX-2.3 on MLU590

The [Arcane Jinx LTX-2.3 LoRA](https://huggingface.co/Cseti/LTX2.3-22B_Arcane-Jinx_v1/tree/d2b019874ff1f659c77775aa236092f5c2114827) generates videos of Jinx from Arcane. The [A100 workflow](../../../models/arcane_jinx_ltx/workflow.json) pairs it at strength 0.8 with the distilled LoRA at 0.5. The workflow adds the trigger `Nfj1nx` to each prompt.

## Inference

The first run downloads the [four weights](../../../models/arcane_jinx_ltx/config.json) from Hugging Face. The MLU runs the BF16 denoiser for 8 Euler ancestral CFG++ steps at guidance 4, then moves layers to host memory to make room for the audio and video decoders.

```sh
bash tianyi/platforms/MLU_590/arcane_jinx_ltx/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/arcane_jinx_ltx.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. Each clip has 33 frames at 576 × 320 and 24 fps. The mean over 16 dimensions was **0.603381** on MLU590 and **0.626386** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model arcane_jinx_ltx
```
