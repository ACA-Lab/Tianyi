# QIE-2511 Color Grade Transfer on MLU590

This Qwen Image Edit 2511 adapter transfers the color grading of a reference onto a content image. It uses the BF16 base with sequential CPU offload and applies both the color and Lightning adapters at weight 1. It generates in four steps and keeps the first image's aspect ratio. [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [Color adapter](https://huggingface.co/ovi054/QIE-2511-Color-Grade-Transfer-LoRA/tree/e968328dd2a7038d1d2f6d503e66326eae1e1df5) · [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/tree/d74eba145674fd7e31b949324e148e21e7118abd)

## Inference

Put both images in `outputs/` and run from the repository root with the shared MLU590 image. Pass the content image first and the color reference second. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/qwen_2511_color_grade_transfer/run.sh \
  --image /outputs/content.png /outputs/reference.png \
  --prompt 'Transfer ONLY the color grading from Image 2 onto Image 1' \
  --seed 42 --output /outputs/qwen_2511_color_grade_transfer/sample.png
```

## Evaluation

PST50 supplies 50 paired inputs. The Judge evaluates style fidelity, content preservation and rendering quality. The archived MLU590 run scored **3.94/5 (0.788)**. [PST50 protocol](../../../../evaluation/pst50/README.md)

```sh
python3 evaluation/pst50/evaluate_MLU590.py --model qwen_2511_color_grade_transfer
```

Images and Judge results go to `outputs/qwen_2511_color_grade_transfer/pst50-mlu590/`.
