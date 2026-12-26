# Qwen Edit 2511 Object Remover on MLU590

[Object Remover](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Remover) is a LoRA for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511). Describe the object to erase in the prompt. The runner downloads the base model and LoRA from Hugging Face and loads them in BF16 on one MLU590.

## Inference

The [A100 entry](../../../models/qwen_edit_2511_object_remover/infer.py) reads the original RGB image and passes your prompt unchanged. Both platforms use 24 steps, true CFG 4 and LoRA weight 1 to produce a 768 × 768 image.

Example input · [castle.jpg](../../../models/qwen_edit_2511_object_remover/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_object_remover/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_object_remover/castle.jpg \
  --prompt 'Remove the tallest tower from the castle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_object_remover
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with seeds 42–91. The [negative prompt](../../../models/qwen_edit_2511_object_remover/config.json) mentions the toy car and its driver for all 50 cases, as in the A100 run.
