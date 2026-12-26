# Nunchaku Qwen-Image-Edit-2509 on MLU590

[Nunchaku](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image-edit-2509/tree/e93a5fb77403d02a5a73c7cc8707b292c6ebc659) compresses the
[Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) transformer to
rank-32 INT4. The text encoder and VAE use BF16. Each component moves from
host memory to the MLU for its part of the edit.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The launcher downloads both pinned
snapshots from Hugging Face. It uses 40 steps, true CFG 4 and a single
space for the negative prompt, as in the A100 preset.

Example input · [castle.jpg](../../../models/nunchaku_qwen_image_edit_2509/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/nunchaku_qwen_image_edit_2509/run.sh \
  --image /workspace/tianyi/models/nunchaku_qwen_image_edit_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

ImgEdit downloads 50 single-turn edits, generates one image per instruction
with CPU seeds 42 through 91 and scores each edit on three dimensions.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model nunchaku_qwen_image_edit_2509
```
