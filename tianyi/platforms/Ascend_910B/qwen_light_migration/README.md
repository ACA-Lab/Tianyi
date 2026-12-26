# Qwen Edit 2509 Light Migration on Ascend 910B

Save the source and reference as `outputs/input.jpg` and `outputs/reference.jpg`. The runner downloads the [weights](https://huggingface.co/dx8152/Qwen-Edit-2509-Light-Migration) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/qwen_light_migration/run.sh --image /outputs/input.jpg /outputs/reference.jpg --prompt '参考色调，移除图1原有的光照并参考图2的光照和色调对图1重新照明' --output /outputs/edit.png
```

Score 50 [PST50](../../../../evaluation/pst50/) pairs with ImgEdit Judge.

```bash
python3 -m evaluation.pst50.evaluate_ascend910b --model qwen_light_migration
```
