# SDXL T2I-Adapter Canny on MLU590

[TencentARC's Canny adapter](https://huggingface.co/TencentARC/t2i-adapter-canny-sdxl-1.0/tree/2d7244ba45ded9129cfbf8e96a4befb7f6094210)
guides SDXL with edges from a source image. Inference uses the fixed FP16
VAE, Euler ancestral sampling for 30 steps, guidance 7.5 and an adapter
scale of 0.8. The runner downloads the pinned adapter, SDXL and VAE
checkpoints from Hugging Face.

Example input · [castle.jpg](../../../models/t2i_adapter_canny_sdxl/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/t2i_adapter_canny_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_canny_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The ImgEdit evaluation downloads the 50-image subset and scores each edit
against the original image and its edit instruction. With the same fixed
VAE, A100 scored 0.540 and MLU590 scored 0.518.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model t2i_adapter_canny_sdxl
```
