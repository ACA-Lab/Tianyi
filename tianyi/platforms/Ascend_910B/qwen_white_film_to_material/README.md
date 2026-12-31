# Qwen White Film to Material on Ascend 910B

Save a white model render as `outputs/input.jpg`. The runner downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) with the [LoRA](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-White_film_to_rendering) and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning).

```bash
bash tianyi/platforms/Ascend_910B/qwen_white_film_to_material/run.sh --image /outputs/input.jpg --prompt 'Give the object a brushed metal finish.' --output /outputs/edit.png
```

On the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, the normalized Judge score was **0.772** on 910B and **0.754** on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_white_film_to_material
```
