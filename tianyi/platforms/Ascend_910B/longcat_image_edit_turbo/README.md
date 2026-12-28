# LongCat-Image-Edit-Turbo on Ascend 910B

Save a photo as `outputs/input.jpg`. [LongCat-Image-Edit-Turbo](https://huggingface.co/meituan-longcat/LongCat-Image-Edit-Turbo) uses eight steps and chooses the output size from the input aspect ratio.

```bash
bash tianyi/platforms/Ascend_910B/longcat_image_edit_turbo/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor painting.' --seed 42 --output /outputs/edited.png
```

Run the 50 [ImgEdit](../../../../evaluation/imgedit/) requests and score the edits.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model longcat_image_edit_turbo
```
