# OneReward on MetaX C500

[OneReward](https://huggingface.co/bytedance-research/OneReward/tree/13f35c0ddf9a9fe24a19c19be1a5f5845791e974)
edits the full image with a white mask and a text instruction. The
[author pipeline](https://github.com/bytedance/OneReward/blob/0d8d826d9e383c32ad97b39f01bd6872e3ea7aa4/src/pipeline_flux_fill_with_cfg.py)
loads the transformer in BF16 and offloads inactive components to the CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
For the first download,
export `HF_TOKEN` for a Hugging Face account with
access to [FLUX.1 Fill dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a).

Example input · [castle.jpg](../../../models/onereward/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/onereward/run.sh \
  --image /workspace/tianyi/models/onereward/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The pipeline uses 1024 × 1024 images, 50 steps, guidance 1, true CFG 4
and the negative prompt `nsfw`. The generator runs on the CPU.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and instructions with seeds
42–91. The normalized mean was **0.442** on C500 and **0.438** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model onereward
```
