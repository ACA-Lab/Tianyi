# QuantFunc Nunchaku Qwen-Image-Edit-2511

M001627 uses a Nunchaku INT4 transformer, BF16 base components and model CPU offload on one A100. Its QwenImageEditPlusPipeline run used 40 steps, true CFG 4 and a single space as the negative prompt with Diffusers 0.37 and Transformers 5.8.1. The publisher adds `edit` to the frozen checkpoint filename on Hugging Face. Its SHA-256 matches the scored file. [Transformer](https://huggingface.co/QuantFunc/Nunchaku-Qwen-Image-EDIT-2511/tree/4ca543a1e91db4183ee16fd5aa5950e0b02803e5) · [Base components](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/quantfunc_nunchaku_qwen_image_edit_2511/run.sh \
  --image /workspace/tianyi/models/quantfunc_nunchaku_qwen_image_edit_2511/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model quantfunc_nunchaku_qwen_image_edit_2511
```

The archived ImgEdit-Bench run scored one source image per instruction using seeds 42–91. The mean across all 50 judge responses was **3.81/5 = 0.762**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
