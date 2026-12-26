# Qwen Image Edit LoRA Collection on MetaX C500

The [collection](https://huggingface.co/strangerzonehf/Qwen-Image-Edit-LoRA-Collection)
provides Anime and Paper Cut adapters for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511).
The [A100 loader](../../../models/qwen_edit_lora_collection/infer.py)
loads both and selects Anime at weight 1 for every edit.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the two allocated render nodes.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_edit_lora_collection/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_lora_collection/run.sh \
  --image /workspace/tianyi/models/qwen_edit_lora_collection/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/result.png
```

The BF16 transformer spans two cards with memory budgets of 18 and 24 GiB.
Sampling uses 50 steps, true CFG 4 and a generator on the first card.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 instructions with device seeds 42–91. After inference
the evaluator uses one card for ImgEdit Judge.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_lora_collection
```
