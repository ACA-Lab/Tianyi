# VIBE Image Edit

M000887 uses the author's Sana editing pipeline with Qwen3-VL conditioning. It prepares the RGB reference at the closest supported aspect ratio, removes padding from the result and restores the original dimensions. Sampling uses 20 steps, text guidance 4.5, image guidance 1.2 and a CUDA generator. [Weights](https://huggingface.co/iitolstykh/VIBE-Image-Edit/tree/d670fc5220d9806dd95e3d27508aaa66e7415c45) · [Source](https://github.com/ai-forever/VIBE/tree/7f0f01f9a6f66d55aa0fec2bf2562c332bba262b)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/vibe_image_edit/run.sh \
  --image /workspace/tianyi/models/vibe_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model vibe_image_edit
```

Run `M000887-edit-11` scored 50 edits on one A100. The ImgEdit Judge mean was **3.75/5 = 0.75**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
