# OneReward

M000279 uses the standard OneReward transformer with the author’s mask-guided pipeline. The original A100 run used 50 steps, guidance 1 and true CFG 4 with model CPU offload. Sign in to Hugging Face with an account that has accepted the FLUX.1 Fill development license to download the base components. [Transformer](https://huggingface.co/bytedance-research/OneReward/tree/13f35c0ddf9a9fe24a19c19be1a5f5845791e974) · [FLUX.1 Fill base](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a) · [Author pipeline](https://github.com/bytedance/OneReward/blob/0d8d826d9e383c32ad97b39f01bd6872e3ea7aa4/src/pipeline_flux_fill_with_cfg.py)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/onereward/run.sh \
  --image /workspace/tianyi/models/onereward/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model onereward
```

The archived ImgEdit-Bench run applied a full-white mask at the source resolution so the entire image was editable. All outputs were 1024 × 1024. All 50 original instructions were scored using seeds 42–91. The judge mean was **2.19/5 = 0.438**, including 15 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
