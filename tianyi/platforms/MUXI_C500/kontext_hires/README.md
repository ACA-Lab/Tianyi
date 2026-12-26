# Kontext HiRes on MetaX C500

[Kontext HiRes](https://huggingface.co/chflame163/kontext_hires/tree/ecd382dba227d813105889c7a4ec9d628360b226)
is a LoRA for instruction-based image editing with
[FLUX.1 Kontext dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33).
The pipeline loads the adapter at scale 1 and uses BF16 with CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the base model and adapter.

Example input · [castle.jpg](../../../models/kontext_hires/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/kontext_hires/run.sh \
  --image /workspace/tianyi/models/kontext_hires/castle.jpg \
  --prompt 'Recover fine details in the brickwork.' \
  --seed 42 --output /outputs/edit.png
```

The runner fits the image to a 512 × 512 square with Lanczos resampling
and a center crop. It uses 20 steps, guidance 3.5 and a device generator.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.574** on C500 and **0.592** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_hires
```
