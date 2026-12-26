# Meissonic on MetaX C500

[Meissonic](https://huggingface.co/MeissonFlow/Meissonic) turns a prompt
into an image by predicting masked visual tokens and decoding them with a
VQ model. The C500 runner uses the [A100 configuration](../../../models/meissonic/config.json)
and the same [LAION ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K)
text encoder.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned card. The first run downloads the weights
from Hugging Face. The FP16 model generates a 512 × 512 image in 50 steps
with guidance 7.5.

```sh
tianyi/platforms/MUXI_C500/meissonic/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The dual-stream blocks process keys in reverse order in groups of 128.
Single-stream blocks round the softmax weights to FP16 before accumulating
in FP32. The scheduler draws tokens on CPU with PyTorch 2.6.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and
seeds 42–141. The CPU detector scores each image against its prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model meissonic
```
