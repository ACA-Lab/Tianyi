# Qwen Image Edit LoRA Collection on MLU590

[This collection](https://huggingface.co/strangerzonehf/Qwen-Image-Edit-LoRA-Collection/tree/59e79f503be7c37f62899fea469acec9175df5c9) adds style adapters to [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9).
The [A100 configuration](../../../models/qwen_edit_lora_collection/config.json) loads Anime and Paper Cut and selects Anime at strength 1.
The MLU590 runs the BF16 pipeline on one card.

## Inference

The launcher downloads the base and both adapters from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_edit_lora_collection/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_lora_collection/run.sh \
  --image /workspace/tianyi/models/qwen_edit_lora_collection/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/anime.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_lora_collection
```

[ImgEdit](../../../../evaluation/imgedit/README.md) runs the 50 original instructions with seeds 42–91, 50 steps and true CFG 4.
The score covers the Anime adapter alone.
