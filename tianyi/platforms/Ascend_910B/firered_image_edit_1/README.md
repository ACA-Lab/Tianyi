# FireRed Image Edit 1.0 on Ascend 910B

Save a photo as `outputs/input.jpg`. FireRed downloads the [weights](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.0/tree/0aea9d520c801c9f4b691cc92f736a7a8628e6a2) on first use and writes a 384 × 384 image.

```bash
bash tianyi/platforms/Ascend_910B/firered_image_edit_1/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Run the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) cases with seeds 42–91.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model firered_image_edit_1
```
