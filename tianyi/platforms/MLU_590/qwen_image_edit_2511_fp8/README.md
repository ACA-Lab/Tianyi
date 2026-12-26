# Qwen Image Edit 2511 FP8 on MLU590

This editor follows a text instruction to change a photograph. The [shared loader](../../../models/qwen_image_edit_2511_fp8/infer.py) downloads the [1038lab FP8 transformer](https://huggingface.co/1038lab/Qwen-Image-Edit-2511-FP8) and the [Qwen 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) encoder, processor, scheduler and VAE from Hugging Face. It converts the FP8 weights to BF16 for inference on one MLU590.

## Inference

The runner resizes it to 512 × 512 and takes 40 steps with true CFG 4 and guidance scale 1. A CPU generator supplies the initial noise on both platforms.

Example input · [castle.jpg](../../../models/qwen_image_edit_2511_fp8/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_image_edit_2511_fp8/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2511_fp8/castle.jpg \
  --prompt 'Turn the picture into a clay sculpture.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Run the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) edits with seeds 42–91 and score them on MLU590.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_2511_fp8
```

The normalized mean was 0.620 on MLU590 and 0.594 on A100.
