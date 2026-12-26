# FLUX.1 Fill Dev

The original BFL transformer checkpoint is loaded via Diffusers' single-file loader with the matching FLUX.1 Fill configuration. The ImgEdit50 contract supplies a white mask over the full source image. The runner uses the frozen edit instruction and CPU seed for each item, generating at 1232 × 1632 with 50 steps, guidance 30 and a 512-token maximum.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux1_fill_dev/run.sh \
  --image /workspace/tianyi/models/flux1_fill_dev/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux1_fill_dev
```

The single-A100 run used BF16, model CPU offload, PyTorch 2.6.0 and Diffusers 0.36.0. The 23.8 GB single-file checkpoint and 19 configuration and shared-component files match the scored revision. The launcher downloads the archived weights and configs from ModelScope. [Model revision](https://modelscope.cn/models/AI-ModelScope/FLUX.1-Fill-dev)

Archived run `M000224-edit-16` scored 50 images. Its ImgEdit Judge mean was **2.48/5 (0.496)**. Seventeen responses violated the rubric's ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
