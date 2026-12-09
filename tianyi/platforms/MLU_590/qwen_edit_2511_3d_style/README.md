# Qwen Image Edit 2511 3D Style

This [3D Style LoRA](https://huggingface.co/tori29umai/QwenImageEdit2511_LoRA/tree/3ca05a1ece5606d4de68ebc564d46713fd77e549)
edits an RGB image with [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9).
The launcher downloads both pinned revisions and runs the shared BF16 pipeline
with sequential CPU offload. It passes the source image at its original size
and requests a 768 × 768 edit with 20 sampling steps.

Put `input.jpg` in the mounted output directory and run the editor from the
repository root.

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_3d_style/run.sh \
    --image /outputs/input.jpg --prompt "Render this scene as a 3D illustration." \
    --seed 42 --output /outputs/edited.png
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) downloads the
fixed 50-image benchmark and scores the edits with the shared Judge.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_3d_style
```
