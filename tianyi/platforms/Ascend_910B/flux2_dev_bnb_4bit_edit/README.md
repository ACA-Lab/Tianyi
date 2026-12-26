# FLUX.2 dev NF4 on Ascend 910B

The text encoder and transformer are unpacked to BF16 in host memory. Place `input.jpg` in `outputs/`. The runner loads the [Hugging Face weights](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) with the [A100 settings](../../../models/flux2_dev_bnb_4bit_edit/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux2_dev_bnb_4bit_edit/run.sh --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --output /outputs/edit.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux2_dev_bnb_4bit_edit
```
