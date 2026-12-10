# Fable 5 LTX 2.3 on MetaX C500

Fable 5 generates vintage illustration-style clips from text. The shared
workflow uses the LTX 2.3 22B development checkpoint, its distilled LoRA at
strength 0.5 and the Fable adapter at strength 1. It generates 33 frames at
896 × 1152 and 24 fps with audio, using eight BF16 Euler ancestral CFG++
steps at guidance 1.
[Fable adapter](https://civitai.com/models/2759067?modelVersionId=3106515)
· [LTX base and distilled LoRA](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9)

Build the shared image from the repository root and select the render node
for your C500. The launcher downloads the published weights on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/fable5_ltx/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fable.mp4
```

The evaluation scores the same 15 prompt and seed pairs as A100 across all
16 VBench dimensions. [VBench fixtures and setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fable5_ltx
```
