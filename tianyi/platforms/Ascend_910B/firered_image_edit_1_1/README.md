# FireRed Image Edit 1.1 on Ascend 910B

Save a photo as `outputs/input.jpg`. The [weights](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/firered_image_edit_1_1/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model firered_image_edit_1_1
```
