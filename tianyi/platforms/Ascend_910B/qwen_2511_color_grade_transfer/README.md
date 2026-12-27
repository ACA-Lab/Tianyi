# QIE-2511 Color Grade Transfer on Ascend 910B

Place the source and color reference in `outputs/`. [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) uses the [Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) and [color grading](https://huggingface.co/ovi054/QIE-2511-Color-Grade-Transfer-LoRA) adapters at weight 1.

```bash
bash tianyi/platforms/Ascend_910B/qwen_2511_color_grade_transfer/run.sh --image /outputs/source.png /outputs/reference.png --prompt 'Transfer ONLY the color grading from Image 2 onto Image 1' --output /outputs/graded.png
```

Score the 50 [PST50](../../../../evaluation/pst50/) pairs with ImgEdit Judge.

```bash
python3 -m evaluation.pst50.evaluate_ascend910b --model qwen_2511_color_grade_transfer
```
