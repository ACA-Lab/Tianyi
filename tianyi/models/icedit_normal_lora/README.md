# ICEdit Normal LoRA

ICEdit places two copies of each RGB input side by side. It edits the right copy with a binary mask, applies the author's diptych prompt to the ImgEdit instruction and returns the right half. Inputs wider or narrower than 512 pixels are resized to width 512, with the scaled height rounded down to a multiple of eight. The evaluator scores the resulting image against the original instruction.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/icedit_normal_lora/run.sh \
  --image /workspace/tianyi/models/icedit_normal_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model icedit_normal_lora
```

The formal run used one 40 GB A100, a BF16 FLUX.1 Fill pipeline with model CPU offload, a CPU generator, 28 steps and guidance 50. The pinned base contains the 23 runtime files recorded for that run. Accept the gated FLUX.1 Fill license before downloading. [Author inference](https://github.com/River-Zhang/ICEdit/blob/74a8f830292b420e96255189a68a183e6b10bcfe/inference.py) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a) · [Adapter revision](https://huggingface.co/RiverZ/normal-lora/tree/8b4a9177f781ead1678b020cbb39f659bb2d2020)

Archived run `M001739-edit-05` scored 50 images. One input ran out of GPU memory on its first attempt and succeeded on retry. Its ImgEdit Judge mean was **3.11/5 (0.622)**. Seventeen responses violated the rubric's ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
