# Leffa on MetaX C500

Leffa transfers the appearance of one person to the pose shown in another
photo. Both platforms run DensePose on CPU and generate a 768 × 1024 image
in FP16 with 50 steps and guidance 2.5.
[Author source](https://github.com/franciszzj/Leffa/tree/05a259104b6927607776c7edb3e86b75406f20aa) ·
[Model weights](https://huggingface.co/franciszzj/Leffa/tree/61d3390f444506f052feedb0b243cd5369c29c89)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/leffa/run.sh \
  --image /assets/pose.jpg /assets/appearance.jpg --seed 42 \
  --output /outputs/transfer.png
```

## Evaluation

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model leffa
```

The [VITON-HD evaluation](../../../../evaluation/viton_hd_edit/README.md)
uses 50 pairs. For each pose source, the person 25 positions ahead in the
same list supplies the appearance reference, wrapping at the end.
The normalized Judge score was **0.468** for the C500 outputs and **0.460**
for the A100 reference.
