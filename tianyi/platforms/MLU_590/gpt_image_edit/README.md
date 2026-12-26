# GPT-Image-Edit on MLU590

[UniVA GPT-Image-Edit](https://github.com/wyhlovecpp/GPT-Image-Edit/tree/60eb6c8d37c1b069bb210bfa08085a58496594d2) edits a photo from a text instruction. Like the [A100 implementation](../../../models/gpt_image_edit/infer.py), it uses three devices. The first runs Qwen, the second runs CLIP and T5, and the third runs FLUX Kontext and its VAE.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [publisher checkpoint](https://huggingface.co/UCSC-VLAA/gpt-image-edit-training/tree/9d4db443c838b0d0fa9e2c61ecc5efa99112a99a) from Hugging Face and [Kontext components](../../../models/kontext_dev/base.json) from ModelScope. Sampling uses 28 steps and guidance 3.5.

Example input · [source.jpg](../../../models/gpt_image_edit/source.jpg)

```sh
MLU_CARDS=0,1,2 bash tianyi/platforms/MLU_590/gpt_image_edit/run.sh \
  --image /workspace/tianyi/models/gpt_image_edit/source.jpg \
  --prompt 'Make the sky golden and keep the castle unchanged.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds 42–91. The normalized Judge score was **0.724** on MLU590 and **0.710** on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model gpt_image_edit
```
