# Radames InstructPix2Pix image-to-image on Ascend 910B

Save a photo as `outputs/input.jpg`. The [weights](https://huggingface.co/radames/instruct-pix2pix-img2img) download on first use. The runner applies EXIF orientation before editing.

```bash
bash tianyi/platforms/Ascend_910B/radames_instruct_pix2pix/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a cartoon.' --output /outputs/edit.png
```

Score the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model radames_instruct_pix2pix
```
