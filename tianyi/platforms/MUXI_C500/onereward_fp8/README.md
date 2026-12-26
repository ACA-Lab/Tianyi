# OneReward FP8 on MetaX C500

[OneReward FP8](https://huggingface.co/yichengup/flux.1-fill-dev-OneReward/tree/3358604bc95e1dbf4b8fa75e87bd5dfd86e531fa)
edits the full image with a white mask and a text instruction. The
[author pipeline](https://github.com/bytedance/OneReward/blob/0d8d826d9e383c32ad97b39f01bd6872e3ea7aa4/src/pipeline_flux_fill_with_cfg.py)
loads the FP8 transformer in BF16 and offloads inactive components to the CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
For the first download, export `HF_TOKEN` for a Hugging Face account with
access to [FLUX.1 Fill dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a).

Example input · [castle.jpg](../../../models/onereward_fp8/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/onereward_fp8/run.sh \
  --image /workspace/tianyi/models/onereward_fp8/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The pipeline uses 1024 × 1024 images, 50 steps, guidance 1, true CFG 4
and the negative prompt `nsfw`. The generator runs on the CPU.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and instructions with seeds
42–91. The normalized mean was **0.49** on both C500 and A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model onereward_fp8
```
