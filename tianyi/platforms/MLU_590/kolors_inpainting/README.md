# Kolors Inpainting on MLU590

Kolors redraws the background of an image using a mask predicted by RMBG-2.0
on the CPU. Inference uses the original ChatGLM encoder, FP16 weights,
sliced attention, and an FP32 VAE decode. The ImgEdit preset uses 768 × 1024,
25 Euler steps, guidance 6, and strength 0.999.
[Weights](https://huggingface.co/Kwai-Kolors/Kolors-Inpainting/tree/3bb98b424c9aa02d11164bf78904a3e7fba17c09) · [Source](https://github.com/Kwai-Kolors/Kolors/tree/038818d244ed103056abd10f429729a26af4d239) · [Mask predictor](https://huggingface.co/1038lab/RMBG-2.0/tree/1cd4787601caeb4c8e826dba7ea8e2163b5208df)

Example input · [castle.jpg](../../../models/kolors_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/kolors_inpainting/run.sh \
  --image /workspace/tianyi/models/kolors_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/garden.png
```

The evaluator downloads the 50 ImgEdit inputs, predicts the masks, and scores
the edited images with ImgEdit Judge.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model kolors_inpainting
```
