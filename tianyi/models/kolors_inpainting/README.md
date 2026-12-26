# Kolors Inpainting

The first stage recreates the archived background masks from each original input with the fixed RMBG-2.0 CPU model. It resizes to 1024 × 1024, applies ImageNet normalization, resamples the sigmoid foreground probabilities to the source size and marks values below 0.5 as white. Each of the 50 benchmark masks is checked against its frozen pixel digest. These are model-predicted masks. The Judge uses the original source image and instruction. The recorded RMBG-2.0 use is under CC BY-NC 4.0. [Predictor release](https://huggingface.co/1038lab/RMBG-2.0/tree/1cd4787601caeb4c8e826dba7ea8e2163b5208df) · [BRIA RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/kolors_inpainting/run.sh \
  --image /workspace/tianyi/models/kolors_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kolors_inpainting
```

The second stage uses the author's ChatGLM encoder, tokenizer and inpainting pipeline with FP16 components, attention slicing and full FP32 VAE upcasting at decode time. One A100 generated 768 × 1024 outputs with 25 Euler steps, guidance 6, strength 0.999, the archived Chinese negative prompt and CPU seeds. The 17 shared runtime files match the original ModelScope revision. [Inference code](https://github.com/Kwai-Kolors/Kolors/tree/038818d244ed103056abd10f429729a26af4d239) · [Model revision](https://huggingface.co/Kwai-Kolors/Kolors-Inpainting/tree/3bb98b424c9aa02d11164bf78904a3e7fba17c09) · [Scored release](https://modelscope.cn/models/Kwai-Kolors/Kolors-Inpainting/files?Revision=2ebd0005bd07d03876b98dbad6dce8f56b3c4cdc)

Archived run `M001048-edit-07` scored 50 images. Its ImgEdit Judge mean was **2.51/5 (0.502)**. Fifteen responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
