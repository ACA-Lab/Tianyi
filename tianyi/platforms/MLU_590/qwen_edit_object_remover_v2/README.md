# Qwen Edit 2511 Object Remover V2 on MLU590

[Object Remover V2](https://huggingface.co/prithivMLmods/QIE-2511-Object-Remover-v2) is a LoRA for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511). It removes an object marked in red and fills in the background. The runner downloads both checkpoints from Hugging Face and loads them on one MLU590 in BF16.

## Inference

Highlight the object to remove in red. The [A100 entry](../../../models/qwen_edit_object_remover_v2/infer.py) reads the original RGB image and adds `Remove the red highlighted object from the scene.` to the start of the prompt. Both platforms use LoRA weight 1, 20 steps and true CFG 4 to produce a 768 × 768 image.

Example input · [marked-sign.png](../../../models/qwen_edit_object_remover_v2/marked-sign.png)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_object_remover_v2/run.sh \
  --image /workspace/tianyi/models/qwen_edit_object_remover_v2/marked-sign.png \
  --prompt 'Remove the marked sign and keep the bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_object_remover_v2
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with seeds 42–91. The judge receives the original instruction without the removal prefix.
