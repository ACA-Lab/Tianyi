# Qwen Image Edit LoRA Collection

The archived loader installs the collection's Anime and Paper Cut adapters on Qwen Image Edit 2511. Each file provides 1,440 tensors in PEFT training-key format. After placing the transformer on two A100s, the scored entry selects Anime at strength 1 for all 50 instructions. The reported score applies to that adapter.

Example input · [castle.jpg](castle.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/qwen_edit_lora_collection/run.sh \
  --image /workspace/tianyi/models/qwen_edit_lora_collection/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
GPU_ID=0,1 python3 evaluation/imgedit/evaluate.py --model qwen_edit_lora_collection
```

The BF16 transformer uses whole-block device mapping with budgets of 18 GiB and 24 GiB. The text encoder and VAE run on the first GPU. The original RGB image is passed as a one-image list with its frozen prompt and CUDA seed. Generation uses 50 steps, true CFG 4 and a single space as the negative prompt. The recorded software was PyTorch 2.6.0, Diffusers 0.39.0 and Transformers 4.57.1. [Adapter collection](https://huggingface.co/strangerzonehf/Qwen-Image-Edit-LoRA-Collection/tree/59e79f503be7c37f62899fea469acec9175df5c9) · [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Archived run `M001982-edit-22` scored 50 images. The ImgEdit Judge mean was **3.74/5 (0.748)**. Twelve responses violated the rubric's ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
