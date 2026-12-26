# FLUX.1-dev Edit v0

The full edit transformer takes the RGB source as a control image. Sampling preserves the input dimensions, uses the original instruction and a CPU generator, and runs 50 steps at guidance 30 with a 512-token maximum. The scored entry uses the undistilled model without an acceleration LoRA.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux_dev_edit_v0/run.sh \
  --image /workspace/tianyi/models/flux_dev_edit_v0/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux_dev_edit_v0
```

The original run used one 40 GB A100, BF16, eight CPU threads, model CPU offload, PyTorch 2.6.0 and Diffusers 0.36.0. Its two edit-transformer files and the 18 shared runtime files match the pinned public revisions. Accept the FLUX.1-dev base-model terms before running. [Edit transformer](https://huggingface.co/sayakpaul/FLUX.1-dev-edit-v0/tree/13c5c2885f8fbe1b4943a1f7d3b9f78f5a06594c) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a)

Archived run `M001776-edit-04` scored 50 images. Its ImgEdit Judge mean was **2.60/5 (0.520)**. Sixteen responses violated the rubric's ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
