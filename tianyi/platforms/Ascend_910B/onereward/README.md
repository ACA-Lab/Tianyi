# OneReward on Ascend 910B

Accept the [FLUX.1 Fill license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) and sign in to Hugging Face. [OneReward](https://huggingface.co/bytedance-research/OneReward) uses a full-image mask. Save the source as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/onereward/run.sh --image /outputs/input.jpg --prompt "Paint the scene in watercolor" --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model onereward
```
