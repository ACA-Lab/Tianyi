# HiDream-O1-Image on MLU590

HiDream-O1-Image edits an image from a text instruction. The BF16 model runs on one MLU590 with 50 UniPC steps, guidance 5 and shift 3. The official sampler produces a native 2048 × 2048 image for this recipe, which is resized to 512 × 512 as in the A100 evaluation. [Checkpoint](https://huggingface.co/HiDream-ai/HiDream-O1-Image/tree/0b0901d99f200389e138c61946af1185f5f49a13)

Use the shared `tianyi:mlu590-comfyui` image.

Example input · [castle.jpg](../../../models/hidream_o1_image/castle.jpg)

```sh
tianyi/platforms/MLU_590/hidream_o1_image/run.sh \
  --image /workspace/tianyi/models/hidream_o1_image/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model hidream_o1_image
```

The evaluation runs the same 50 single-turn prompts and source images as A100. [ImgEdit scoring](../../../../evaluation/imgedit/README.md)
