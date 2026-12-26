# QuantFunc Nunchaku Qwen-Image-Edit-2511 on MLU590

This image editor uses QuantFunc's rank-256 INT4 checkpoint with the Qwen
Image Edit 2511 text encoder and VAE. The MLU launcher loads the original
packed weights and runs the grouped INT4 and AWQ operations on MLU. The
preset uses 40 steps, true CFG 4 and a CPU random generator.
[Transformer](https://huggingface.co/QuantFunc/Nunchaku-Qwen-Image-EDIT-2511/tree/4ca543a1e91db4183ee16fd5aa5950e0b02803e5) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Example input · [castle.jpg](../../../models/quantfunc_nunchaku_qwen_image_edit_2511/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/quantfunc_nunchaku_qwen_image_edit_2511/run.sh \
  --image /workspace/tianyi/models/quantfunc_nunchaku_qwen_image_edit_2511/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The ImgEdit evaluator downloads the same fixed 50 single-turn cases and scores
them with the three-dimension Judge used in the A100 run.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model quantfunc_nunchaku_qwen_image_edit_2511
```
