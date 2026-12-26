# Qwen Image Edit 2511 on MetaX C500

Qwen Image Edit 2511 applies a text instruction to a reference image. The launcher uses the original BF16 model with 40 denoising steps and chooses the output size from the input image. It downloads the pinned weights from Hugging Face. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/qwen_image_edit_2511/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_edit_2511/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2511/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511 --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511 --phase generate
```

Share or copy `outputs/qwen_image_edit_2511/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511 --phase score --a100-judge
```

The accepted C500 run scored **0.778** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
