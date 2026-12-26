# FLUX.2 Klein Schematic Relative Depth on MetaX C500

The [Schematic LoRA collection](https://huggingface.co/nomadoor/flux-2-klein-9B-schematic-lora)
includes an adapter for estimating relative depth from an RGB image. This
runner loads the relative-depth adapter at weight 1 on Klein Base 9B.
It uses the [A100 pipeline](../../../models/klein_schematic_depth/infer.py)
with BF16 weights, sequential CPU offload, 20 steps and guidance 4.
The pipeline receives the original RGB image and returns a 512 × 512 image.

## Inference

Follow the [C500 setup](../README.md#setup) for one card. Accept the
[Klein Base 9B terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
and set `HF_TOKEN` to download the model.

Example input · [castle.jpg](../../../models/klein_schematic_depth/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_schematic_depth/run.sh \
  --image /workspace/tianyi/models/klein_schematic_depth/castle.jpg \
  --prompt 'Show the depth of the castle and its surroundings.' \
  --seed 42 --output /outputs/depth.png
```

## Evaluation

The [ImgEdit evaluation](../../../../evaluation/imgedit/MUXI_C500.md#klein-schematic-relative-depth-on-c500)
uses 50 editing instructions with CPU seeds 42–91. Prepare and generate on
C500, then run the reference Judge on an A100 with the same output directory.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_schematic_depth --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_schematic_depth --phase generate
```

On the A100 host, run

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_schematic_depth --phase score
```
