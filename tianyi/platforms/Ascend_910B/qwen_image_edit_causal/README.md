# LightX2V Qwen Image Edit Causal on Ascend 910B

Save a photo as `outputs/input.jpg`. The [weights](https://huggingface.co/lightx2v/Qwen-Image-Edit-Causal) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_edit_causal/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_image_edit_causal
```
