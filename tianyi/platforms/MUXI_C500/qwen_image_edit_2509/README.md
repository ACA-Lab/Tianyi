# Qwen Image Edit 2509 on MetaX C500

Qwen Image Edit 2509 edits a reference image from a text instruction. This launcher uses the original BF16 checkpoint with sequential CPU offload and generates each edit in 40 steps. It downloads the pinned weights from Hugging Face. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/qwen_image_edit_2509/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_edit_2509/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2509 --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2509 --phase generate
```

Share or copy `outputs/qwen_image_edit_2509/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2509 --phase score --a100-judge
```

The accepted C500 run scored **0.766** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
