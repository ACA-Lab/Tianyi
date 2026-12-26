# Qwen Image Edit 2511 FP8 on MetaX C500

This model uses the 1038lab FP8 checkpoint with the text encoder and VAE from Qwen Image Edit 2511. It resizes the source to 512 × 512 and applies the edit in 40 steps with sequential CPU offload. The launcher downloads both models from fixed Hugging Face revisions. [FP8 checkpoint](https://huggingface.co/1038lab/Qwen-Image-Edit-2511-FP8/tree/f0487a2fd231fbf91b5267650cde228aeb4441b4) · [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/qwen_image_edit_2511_fp8/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_edit_2511_fp8/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2511_fp8/castle.jpg \
  --prompt 'Turn the picture into a clay sculpture.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_fp8 --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_fp8 --phase generate
```

Share or copy `outputs/qwen_image_edit_2511_fp8/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_fp8 --phase score --a100-judge
```

The accepted C500 run scored **0.608** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
