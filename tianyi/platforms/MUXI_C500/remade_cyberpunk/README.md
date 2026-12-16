# Remade Cyberpunk on MetaX C500

This LoRA gives Wan2.1 videos a cyberpunk look. The runner merges the 400
text-to-video adapter pairs in FP32 and leaves out the 80 image-only pairs,
just as the [A100 pipeline](../../../models/remade_cyberpunk/README.md) does.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) and the
[adapter](https://huggingface.co/Remade-AI/Cyberpunk) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/remade_cyberpunk/run.sh \
  --prompt 'A tram passes neon signs on a rainy street.' --seed 42 --output /outputs/remade_cyberpunk.mp4
```

The model generates 33 frames at 480 × 320 and 8 fps. It uses 12 UniPC steps,
guidance 6 and shift 5. The transformer runs in BF16 on one C500.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip for
each of 15 prompts with seeds 42–56. The CPU scorer reports the mean of
16 dimension scores for this short-clip benchmark.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_cyberpunk
```
