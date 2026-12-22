# AltDiffusion on MetaX C500

[AltDiffusion](https://huggingface.co/BAAI/AltDiffusion) generates images from
English and Chinese prompts. The C500 runner uses the [A100 configuration](../../../models/alt_diffusion/config.json)
and selects PyTorch's math attention backend for the text encoder so it respects
the padding mask.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the weights from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/alt_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates a 512 × 512 image
for each of the first 100 prompts with CPU seeds 42–141. Both platforms use
FP16, 50 PNDM steps and guidance 7.5.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model alt_diffusion
```
