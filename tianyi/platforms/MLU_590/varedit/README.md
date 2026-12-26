# VAREdit 2B

VAREdit edits a source image from a text instruction. The author’s
sampler runs at 512 × 512 and restores the source dimensions on export.
The launcher uses CFG 3 and temperature 0.1, and downloads the pinned
checkpoint, T5 encoder, and Infinity VAE from Hugging Face.
[Weights](https://huggingface.co/HiDream-ai/VAREdit/tree/290181d9b28d6f98ea47afa9cde6b78c48f8145a)
· [Author code](https://github.com/HiDream-ai/VAREdit/tree/31c9868853577c8640a8a348ae3f9d5e1b27d9b7)

Example input · [input.jpg](../../../models/varedit/input.jpg)

```sh
bash tianyi/platforms/MLU_590/varedit/run.sh \
  --image /workspace/tianyi/models/varedit/input.jpg \
  --prompt 'Add a red scarf' \
  --seed 42 --output /outputs/edit.png
```

The ImgEdit evaluator prepares the same 50 source images and prompts as
the A100 run, then scores the edited images with ImgEdit Judge.
[Dataset and scoring](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model varedit
```
