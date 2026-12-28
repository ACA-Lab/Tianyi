# Qwen Edit 2511 Lighting Remap on Ascend 910B

Save a photo as `outputs/input.jpg`. Set the light color and rectangle in `outputs/requests.jsonl` using pixel coordinates from the top left.

```json
{"image":"/outputs/input.jpg","color":"#ffcc88","rectangle":[16,16,96,96],"prompt":"Add warm light from the upper left.","seed":42,"output":"/outputs/relit.png"}
```

The runner downloads [Qwen Edit 2511 Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) and the [Lighting Remap LoRA](https://huggingface.co/zooeyy/Qwen-Edit-2511_LightingRemap_Alpha0.2).

```bash
bash tianyi/platforms/Ascend_910B/qwen_lighting_remap/run.sh --requests /outputs/requests.jsonl
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with the same color blocks as A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_lighting_remap
```
