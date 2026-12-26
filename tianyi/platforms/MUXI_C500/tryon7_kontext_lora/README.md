# TryOn7 Kontext on MetaX C500

[TryOn7](https://huggingface.co/xuminglong/kontext-tryon7) is a LoRA for
clothing edits. It runs on [FLUX.1 Kontext dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
in BF16. The A100 image loader fits each source photo to 512 × 768 with
a centered crop and Lanczos resampling.

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select
your assigned GPU. [Export the A100 lookup table](../pyramid_flow_sd3/README.md#inference)
once to match the A100 noise generator. Put `a100-trig.npz` in `outputs/`. The first run downloads the base model from
ModelScope and the LoRA from Hugging Face.

Example input · [outfit-board.png](../../../models/tryon7_kontext_lora/outfit-board.png)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/tryon7_kontext_lora/run.sh \
  --image /workspace/tianyi/models/tryon7_kontext_lora/outfit-board.png \
  --prompt 'Put the reference outfit on the person.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

On C500, keep `TIANYI_ASSET_DIR` set and prepare the 50 [ImgEdit](../../../../evaluation/imgedit/MUXI_C500.md#tryon7-kontext-on-metax-c500)
inputs. Each edit uses 20 FlowMatch Euler steps with guidance 3.5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora --phase generate
```

Copy `outputs/tryon7_kontext_lora/imgedit50_muxic500/` to the same path on
the A100 host or share the directory. Run the Judge there to score each edit
against the original instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model tryon7_kontext_lora --phase score
```
