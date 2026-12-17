# TryOn7 Kontext on MetaX C500

[TryOn7](https://huggingface.co/xuminglong/kontext-tryon7) is a LoRA for
clothing edits. It runs on [FLUX.1 Kontext dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
in BF16. The A100 image loader fits each source photo to 512 × 768 with
a centered crop and Lanczos resampling.

## Inference

Build the [C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to your card. Follow the [A100 lookup table instructions](../pyramid_flow_sd3/README.md#inference)
once to match the device generator's rounding. Place `a100-trig.npz` and
your photo in `outputs/`. The first run downloads the base model from
ModelScope and the LoRA from Hugging Face.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/tryon7_kontext_lora/run.sh \
  --image /outputs/source.jpg --prompt 'Change the jacket to blue.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set for [ImgEdit](../../../../evaluation/imgedit/README.md).
The C500 generates 50 edits in 20 FlowMatch Euler steps with guidance 3.5.
The A100 Judge scores each edit against the original instruction. For
separate hosts, follow the [three phases](../../../../evaluation/imgedit/README.md#tryon7-kontext-on-metax-c500).

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora
```
