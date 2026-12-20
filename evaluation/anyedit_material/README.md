# AnyEdit material transfer

This evaluation uses the 50 original `visual_material_transfer` rows in the AnyEdit-Test archive, in annotation order. Each row binds the source photograph, the material sample and the object named in the instruction. The benchmark loader uses the archive’s `image_file`, `visual_input` and `edit` fields, expands the authors’ material placeholder, and uses seeds 42–91. The AnyEdit team publishes this test set under CC BY 4.0. Source photographs retain their original attribution. [AnyEdit project and dataset](https://github.com/ZJU4EmbodiedAI/AnyEdit/tree/60e214e5f1428e9df9a2919018a8c41cad262c03) · [Official test archive](https://drive.google.com/file/d/1V-Z4agWoTMzAYkRJQ1BNz0-i79eAVWt4/view)

The Judge sees the original photograph, the reference material and the generated output in order. The **adjust** rubric scores the named material change, preservation and image quality. The normalized score divides the mean of the 50 per-image ratings by five. [Judge and scoring](../imgedit/README.md)

## MetaX C500

Follow the [Qwen Edit 2509 setup](../../tianyi/platforms/MUXI_C500/qwen_2509_material_transfer/README.md#inference)
to build the shared image and select one card. The evaluator downloads the
official AnyEdit-Test archive and the [ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit/tree/f8de753484a2b6bd37f135fd20d308b66b09a523/ImgEdit_Judge).
It uses seeds 42–91 in annotation order.

```sh
python3 -m evaluation.anyedit_material.evaluate_MUXIC500 --model qwen_2509_material_transfer
```

The C500 Judge projects image patches on CPU and uses SDPA on the card.
All 50 ratings contribute to the mean, including the four C500 responses
that violated the score ordering instruction. The normalized scores were
0.500 on A100 and 0.480 on C500.
