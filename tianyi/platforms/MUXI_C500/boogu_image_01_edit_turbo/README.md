# Boogu Image 0.1 Edit Turbo on MetaX C500

[Boogu Image 0.1 Edit Turbo](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit-Turbo) edits a reference image from a text instruction.
The distilled model uses four DMD steps with text and image guidance set to 1.
The output follows the input resolution.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned render
node. The first run downloads the
BF16 weights from Hugging Face. The pipeline offloads idle components to CPU.

Example input · [castle.jpg](../../../models/boogu_image_01_edit_turbo/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/boogu_image_01_edit_turbo/run.sh \
  --image /workspace/tianyi/models/boogu_image_01_edit_turbo/castle.jpg \
  --prompt 'Turn this image into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) pairs each
of 50 source images with its own instruction and scores the edits with ImgEdit Judge.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model boogu_image_01_edit_turbo
```
