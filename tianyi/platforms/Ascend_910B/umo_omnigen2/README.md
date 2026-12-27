# UMO OmniGen2 on Ascend 910B

The first run downloads [OmniGen2](https://modelscope.cn/models/OmniGen2/OmniGen2) and the
[UMO adapter](https://huggingface.co/bytedance-research/UMO).
Save your photo as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/umo_omnigen2/run.sh \
    --image /outputs/input.jpg --prompt "Turn the photo into a clay sculpture." \
    --output /outputs/edit.png
```

Run the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions with seeds 42–91.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model umo_omnigen2
```
