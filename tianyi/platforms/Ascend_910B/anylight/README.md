# AnyLight on Ascend 910B

Save the material preview and lighting reference as `outputs/input.jpg` and `outputs/reference.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the [LoRA](https://huggingface.co/lilylilith/QIE-2511-MP-AnyLight).

```bash
bash tianyi/platforms/Ascend_910B/anylight/run.sh --image /outputs/input.jpg /outputs/reference.jpg --prompt 'Apply the lighting from image 2 to image 1.' --output /outputs/edit.png
```

Score 50 [HY3D-Bench](../../../../evaluation/anylight/) pairs with ImgEdit Judge. For an exact replay, put the original pairs in `outputs/anylight/anylight50-ascend910b/frozen_inputs/`. Otherwise the evaluator recreates them.

```bash
python3 -m evaluation.anylight.evaluate_ascend910b --model anylight
```
