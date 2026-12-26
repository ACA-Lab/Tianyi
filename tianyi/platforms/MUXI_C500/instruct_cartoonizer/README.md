# Instruction-Tuning SD Cartoonizer on MetaX C500

[Cartoonizer](https://huggingface.co/instruction-tuning-sd/cartoonizer) is an
InstructPix2Pix model fine-tuned to turn photos into cartoons. The C500 entry
uses the [A100 configuration](../../../models/instruct_cartoonizer/config.json)
and loads the same Hugging Face weights in FP16. It resizes the RGB input
to 512 × 512 and runs 25 Euler ancestral steps with text guidance 7.0 and
image guidance 1.5.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select one card. From the repository root, run the author's example
instruction on a photo.

Example input · [castle.jpg](../../../models/instruct_cartoonizer/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/instruct_cartoonizer/run.sh \
  --image /workspace/tianyi/models/instruct_cartoonizer/castle.jpg \
  --prompt 'Turn the castle into a cartoon.' \
  --seed 42 --output /outputs/cartoon.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instruct_cartoonizer
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses each
image's own editing instruction. The Judge scores all 50 edits and writes the
normalized mean to `outputs/instruct_cartoonizer/imgedit50_muxic500/metrics.json`.
