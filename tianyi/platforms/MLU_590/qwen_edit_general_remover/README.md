# Qwen Image Edit General Remover on MLU590

[General Remover](https://huggingface.co/starsfriday/Qwen-Image-Edit-Remover-General-LoRA) is a LoRA for removing objects from photographs. The launcher downloads the original Qwen Image Edit model and the adapter from Hugging Face.

## Inference

Place a photo in `outputs/` and name the object to remove. The example saves the edited image to `outputs/street.png`.

```bash
bash tianyi/platforms/MLU_590/qwen_edit_general_remover/run.sh \
    --image /outputs/photo.jpg --prompt "Remove the red car from the street." \
    --seed 42 --output /outputs/street.png
```

The [A100 workflow](../../../models/qwen_edit_general_remover/config.json) resizes the input to 512 × 512 and applies the adapter at weight 1.0. It uses 50 steps and true CFG 4.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_general_remover
```

[ImgEdit](../../../../evaluation/imgedit/README.md) covers 50 editing instructions, including tasks beyond object removal. The normalized mean was 0.634 on MLU590 and 0.640 on A100.
