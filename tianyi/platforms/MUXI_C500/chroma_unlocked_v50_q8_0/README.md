# Chroma Unlocked v50 Q8_0 on MetaX C500

Chroma Unlocked generates images from text. The
[A100 workflow](../../../models/chroma_unlocked_v50_q8_0/workflow.json)
uses the [Q8_0 checkpoint](https://huggingface.co/silveroxides/Chroma-GGUF/tree/2f8f007ec4d125941b263a52cea3a81d853b53d6/chroma-unlocked-v50)
and the [T5 encoder and VAE](https://huggingface.co/SG161222/SPARK.Chroma_preview/tree/b23f3f761302b9b33ad6de7c1f5ae4d7fc3646f2).
The first run downloads all three files from Hugging Face.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. From the
repository root, use the shared `tianyi:muxic500` image to generate one
512 × 512 image with DPM++ 2M, the simple scheduler, 50 steps and CFG 7.5.

```sh
bash tianyi/platforms/MUXI_C500/chroma_unlocked_v50_q8_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/)
with CPU seeds 42–141 and an empty negative prompt. C500 scored
0.85625 across the two categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma_unlocked_v50_q8_0
```
