# Qwen Edit 2511 Zoom Master on MLU590

[Zoom Master](https://huggingface.co/prithivMLmods/QIE-2511-Zoom-Master/tree/ed59a5ea5a863fa033582322d3e164a761c00cf5) is a LoRA for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) that zooms into a region marked in red.
The [A100 entry](../../../models/qwen_edit_zoom_master/infer.py) resizes the RGB image to 512 × 512 and prepends `Zoom into the red highlighted area.` to each instruction. MLU590 uses the same preprocessing.

## Inference

Mark the region to enlarge in red. Run from the repository root. The launcher downloads both sets of weights from Hugging Face.

Example input · [marked-sign.png](../../../models/qwen_edit_zoom_master/marked-sign.png)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_zoom_master/run.sh \
  --image /workspace/tianyi/models/qwen_edit_zoom_master/marked-sign.png \
  --prompt 'Show a close-up of the sign.' \
  --seed 42 --output /outputs/zoom.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_zoom_master
```

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with CPU seeds 42–91.
Each edit uses the LoRA at strength 1, 16 steps and true CFG 4.
