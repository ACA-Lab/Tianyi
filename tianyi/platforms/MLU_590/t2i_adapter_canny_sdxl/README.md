# SDXL T2I-Adapter Canny on MLU590

[TencentARC's Canny adapter](https://huggingface.co/TencentARC/t2i-adapter-canny-sdxl-1.0/tree/2d7244ba45ded9129cfbf8e96a4befb7f6094210)
guides SDXL with edges from a source image. Inference uses the fixed FP16
VAE, Euler ancestral sampling for 30 steps, guidance 7.5 and an adapter
scale of 0.8. The runner downloads the pinned adapter, SDXL and VAE
checkpoints from Hugging Face.

Put the source image in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MLU_590/t2i_adapter_canny_sdxl/run.sh \
  --image /outputs/input.png --prompt "A watercolor landscape" \
  --seed 42 --output /outputs/result.png
```

The ImgEdit evaluation downloads the 50-image subset and scores each edit
against the original image and its edit instruction. With the same fixed
VAE, A100 scored 0.540 and MLU590 scored 0.518.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model t2i_adapter_canny_sdxl
```
