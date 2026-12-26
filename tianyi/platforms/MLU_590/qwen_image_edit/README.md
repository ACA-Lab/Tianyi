# Qwen Image Edit on MLU590

[Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) changes an image according to a text instruction. The launcher downloads the original checkpoint from Hugging Face and keeps the text encoder, transformer and VAE on one MLU590 in BF16.

## Inference

Place an image in `outputs/`. The container reads and writes that directory as `/outputs`.

```bash
bash tianyi/platforms/MLU_590/qwen_image_edit/run.sh \
    --image /outputs/photo.jpg --prompt "Give the photo a claymation style." \
    --seed 42 --output /outputs/clay.png
```

The [A100 settings](../../../models/qwen_image_edit/config.json) use 50 steps and true CFG 4. The pipeline chooses the output dimensions from the input image.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores one edit for each of 50 image and instruction pairs. The normalized mean was 0.752 on MLU590 and 0.746 on A100.
