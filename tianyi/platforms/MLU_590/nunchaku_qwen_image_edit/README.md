# Nunchaku Qwen-Image-Edit on MLU590

[Nunchaku](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image-edit/tree/1e4b8c0dfe2309e67672cfc696fe0ebd3d0280d3) compresses the
[Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) transformer to
rank-32 INT4. The text encoder and VAE use BF16. Each component moves from
host memory to the MLU for its part of the edit.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The launcher downloads both pinned
snapshots from Hugging Face. It uses 50 steps, true CFG 4 and a single
space for the negative prompt, as in the A100 preset.

Example input · [castle.jpg](../../../models/nunchaku_qwen_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/nunchaku_qwen_image_edit/run.sh \
  --image /workspace/tianyi/models/nunchaku_qwen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

ImgEdit downloads 50 single-turn edits, generates one image per instruction
with CPU seeds 42 through 91 and scores each edit on three dimensions.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model nunchaku_qwen_image_edit
```
