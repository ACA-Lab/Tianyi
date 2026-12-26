# Watermark Remover Kontext LoRA on MLU590

[Watermark Remover](https://huggingface.co/prithivMLmods/Kontext-Watermark-Remover/tree/551779e04e9f40720824b99e70fee253682dc91d)
is a FLUX.1 Kontext LoRA for restoring the background behind text and logos.
The [A100 entry](../../../models/watermark_remover_kontext_lora/infer.py) supplies the original image dimensions.
Kontext adjusts the output to fit a limit of 1,048,576 pixels.

## Inference

The launcher downloads the [base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the LoRA from Hugging Face. It adds the author's instruction
from [config.json](../../../models/watermark_remover_kontext_lora/config.json) to your prompt.

Example input · [castle.jpg](../../../models/watermark_remover_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/watermark_remover_kontext_lora/run.sh \
  --image /workspace/tianyi/models/watermark_remover_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/wood.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model watermark_remover_kontext_lora
```

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with CPU seeds 42–91.
Both platforms use BF16, 28 steps, guidance 2.5 and LoRA strength 1.
The judge receives the original benchmark instruction for each image.
