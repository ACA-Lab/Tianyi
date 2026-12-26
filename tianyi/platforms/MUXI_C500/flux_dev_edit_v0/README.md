# FLUX.1-dev Edit v0 on MetaX C500

FLUX.1-dev Edit v0 edits an RGB reference using a text instruction and a fine-tuned FLUX transformer. The runner passes the source dimensions to the same inference entry as A100 and uses BF16, 50 steps, guidance 30 and a CPU seed. C500 splits large attention queries to fit the card's memory. [Base weights](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a) · [Edit transformer](https://huggingface.co/sayakpaul/FLUX.1-dev-edit-v0/tree/13c5c2885f8fbe1b4943a1f7d3b9f78f5a06594c)

## Inference

Build the shared image, set `MUXI_RENDER_DEVICE` to the allocated C500 render node, and provide `HF_TOKEN` with read access to the base weights. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux_dev_edit_v0/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux_dev_edit_v0/run.sh \
  --image /workspace/tianyi/models/flux_dev_edit_v0/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The evaluator uses the same 50 sources, edit instructions and seeds as A100. After regenerating 11 cases at their original input dimensions, the 50 C500 outputs scored **0.506** and the A100 outputs scored **0.520**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux_dev_edit_v0
```
