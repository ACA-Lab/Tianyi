# Serega Image 1 Mini on MetaX C500

Serega Image 1 Mini is a DCGAN that generates 64 × 64 RGB images from
random noise. C500 uses the same FP32 generator, checkpoint and seeded CPU
noise as A100.

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated card. The launcher requests the
pinned [Hugging Face checkpoint](https://huggingface.co/JuicesAI/serega-image-1-mini/tree/464fb73148e0dd895e1836b78a6add1b8ec9ee80).
The repository returns HTTP 401 for anonymous access. Set an `HF_TOKEN`
with access, or put an authorized copy of the exact checkpoint in
`outputs/` and pass `--checkpoint /outputs/serega-image-1-mini.pt`.

```bash
tianyi/platforms/MUXI_C500/serega_image_1_mini/run.sh --seed 42
```

## Evaluation

The [distribution evaluation](../../../../evaluation/serega_distribution/)
generates 100 images and scores them against 13 archived Commons crops.

For a local checkpoint, place the file in `outputs/serega_distribution/muxic500/`
and add `--checkpoint /outputs/serega-image-1-mini.pt`.

```sh
python3 -m evaluation.serega_distribution.evaluate_MUXIC500
```
