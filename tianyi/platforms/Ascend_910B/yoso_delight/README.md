# YOSO Delight on Ascend 910B

Save a photo as `outputs/input.jpg`. [StableDelight](https://huggingface.co/Stable-X/yoso-delight-v0-4-base/tree/a06a968fbc59830ad36f2a7256d191bd0c20d3ce) removes illumination in one step and restores the original image size. The shared launcher takes a prompt, which YOSO ignores.

```sh
bash tianyi/platforms/Ascend_910B/yoso_delight/run.sh \
  --image /outputs/input.jpg --prompt "Remove shadows" --output /outputs/diffuse.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, including edits outside YOSO's lighting task.

```sh
python3 -m evaluation.imgedit.evaluate_ascend910b --model yoso_delight
```
