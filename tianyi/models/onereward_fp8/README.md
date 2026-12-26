# OneReward FP8

M002304 uses the publisher’s single-file FP8 transformer loaded in BF16 with the author’s mask-guided pipeline. The original A100 run used 50 steps, guidance 1 and true CFG 4 with model CPU offload. Sign in to Hugging Face with an account that has accepted the FLUX.1 Fill development license to download the base components. [Transformer](https://huggingface.co/yichengup/flux.1-fill-dev-OneReward/tree/3358604bc95e1dbf4b8fa75e87bd5dfd86e531fa) · [FLUX.1 Fill base](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a) · [Author pipeline](https://github.com/bytedance/OneReward/blob/0d8d826d9e383c32ad97b39f01bd6872e3ea7aa4/src/pipeline_flux_fill_with_cfg.py)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/onereward_fp8/run.sh \
  --image /workspace/tianyi/models/onereward_fp8/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model onereward_fp8
```

The archived ImgEdit-Bench run applied a full-white mask at the source resolution so the entire image was editable. All outputs were 1024 × 1024. All 50 original instructions were scored using seeds 42–91. The judge mean was **2.45/5 = 0.49**, including 14 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
