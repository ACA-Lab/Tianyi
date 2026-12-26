# White-box Cartoonizer on Ascend 910B

Save a photo as `outputs/input.jpg`. The model uses the [original SavedModel weights](https://huggingface.co/sayakpaul/whitebox-cartoonizer). Only the [ImgEdit Judge](../../../../evaluation/imgedit/) reads the editing instructions.

```bash
bash tianyi/platforms/Ascend_910B/whitebox_cartoonizer/run.sh --image /outputs/input.jpg --output /outputs/cartoon.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model whitebox_cartoonizer
```
