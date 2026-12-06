# Qwen Edit 2509 Light Migration on MetaX C500

Light Migration transfers lighting and color tone from a reference photo to a source photo. It uses the FP8 Qwen Edit 2509 checkpoint with a relighting adapter and the eight-step Lightning adapter. The launcher downloads the pinned weights from Hugging Face. [Relighting adapter](https://huggingface.co/dx8152/Qwen-Edit-2509-Light-Migration/tree/402a49e4afaf739e7dc21da3549ae9353db9759b) · [FP8 checkpoint](https://huggingface.co/aidiffuser/Qwen-Image-Edit-2509/tree/24b201bef83f0818a0470650c653541a9721dd41) · [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/9a392ba6feafa277f7400d8eb5b4bcd003482583)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `source.png` and `reference.png` in your input directory, and pass the source first.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_light_migration/run.sh \
  --image /assets/source.png /assets/reference.png \
  --prompt "参考色调，移除图1原有的光照并参考图2的光照和色调对图1重新照明" \
  --seed 42 --output /outputs/relit.png
```

## Evaluation

```sh
python3 -m evaluation.pst50.evaluate_MUXIC500 --model qwen_light_migration
```

The [PST50 relighting benchmark](../../../../evaluation/pst50/README.md) scores 50 edits using the source and its assigned lighting reference. The accepted C500 score was **0.614**.
