# Klein 4B Zoom LoRA on Ascend 910B

Mark the area to zoom in red and save the image as `outputs/input.jpg`. The runner downloads [Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and the [Zoom LoRA](https://huggingface.co/fal/flux-2-klein-4B-zoom-lora).

```bash
bash tianyi/platforms/Ascend_910B/klein_zoom_lora/run.sh --image /outputs/input.jpg --prompt 'Show the details of the window.' --output /outputs/edit.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model klein_zoom_lora
```
