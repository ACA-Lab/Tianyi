# FireRed Image Edit 1.1 on MetaX C500

[FireRed Image Edit 1.1](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1/tree/3bc3f2a12722fd9883eb6357500de191d56baaf5)
edits a single RGB image from a text instruction. Both platforms use
Quanto INT8 weights for the text encoder and transformer, keeping the
output projection and VAE in BF16. Generation on C500 uses PyTorch attention.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the model from Hugging Face.

Example input · [castle.jpg](../../../models/firered_image_edit_1_1/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/firered_image_edit_1_1/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1_1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) generates 50 edits with
the [A100 settings](../../../models/firered_image_edit_1_1/config.json), including 40 steps,
true CFG 4 and CPU seeds 42–91. The normalized scores were 0.814 on C500
and 0.818 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model firered_image_edit_1_1
```
