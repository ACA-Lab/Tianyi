# QIE-2511 Color Grade Transfer on MetaX C500

[Color Grade Transfer](https://huggingface.co/ovi054/QIE-2511-Color-Grade-Transfer-LoRA)
applies the colors of a reference photo to a content image. The A100 and
C500 runners use [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
in BF16 with sequential CPU offload. Both the color adapter and the
[four-step Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)
have weight 1. The true CFG scale is 1.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and
set `MUXI_RENDER_DEVICE` to your assigned card. Weights download from Hugging
Face on first use.

Example inputs · [castle.jpg](../../../models/qwen_2511_color_grade_transfer/castle.jpg) · [warm-studio.jpg](../../../models/qwen_2511_color_grade_transfer/warm-studio.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_2511_color_grade_transfer/run.sh \
  --image /workspace/tianyi/models/qwen_2511_color_grade_transfer/castle.jpg \
          /workspace/tianyi/models/qwen_2511_color_grade_transfer/warm-studio.jpg \
  --prompt 'Transfer only the color grading from image 2 to image 1.' \
  --seed 42 --output /outputs/graded.png
```

## Evaluation

[PST50](../../../../evaluation/pst50/README.md) supplies 50 content and
reference pairs. With seeds 42–91 the runner produces 1376 × 768 images.
ImgEdit Judge scored both platforms **3.93/5** (0.786 normalized).

```sh
python3 -m evaluation.pst50.evaluate_MUXIC500 --model qwen_2511_color_grade_transfer
```
