# LongCat-Image-Edit on Ascend 910B

Save a photo as `outputs/input.jpg`. [LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit) uses 50 steps at guidance 4.5 and chooses the output size from the input aspect ratio.

```bash
bash tianyi/platforms/Ascend_910B/longcat_image_edit/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor painting.' --seed 42 --output /outputs/edited.png
```

Run the 50 [ImgEdit](../../../../evaluation/imgedit/) requests and score the edits.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model longcat_image_edit
```
