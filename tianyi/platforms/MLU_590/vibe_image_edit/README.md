# VIBE Image Edit on MLU590

VIBE uses a Sana editing transformer and a Qwen3-VL text encoder. The BF16 pipeline uses 20 denoising steps, text guidance 4.5 and image guidance 1.2, and returns the edited image at the source resolution. [Checkpoint](https://huggingface.co/iitolstykh/VIBE-Image-Edit/tree/d670fc5220d9806dd95e3d27508aaa66e7415c45)

Example input · [castle.jpg](../../../models/vibe_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/vibe_image_edit/run.sh \
  --image /workspace/tianyi/models/vibe_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/output.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model vibe_image_edit
```

The evaluation edits the 50 frozen ImgEdit-Bench images and scores each source and output pair with the BF16 ImgEdit Judge. [Evaluation protocol](../../../../evaluation/imgedit/README.md)
