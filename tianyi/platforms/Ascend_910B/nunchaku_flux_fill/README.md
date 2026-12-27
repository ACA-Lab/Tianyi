# Nunchaku FLUX.1 Fill on Ascend 910B

Accept the [FLUX.1 Fill license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) and sign in to Hugging Face. The [INT4 transformer](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-fill-dev) edits the entire image with a white mask. Save the input as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/nunchaku_flux_fill/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a hilltop castle' --seed 42 --output /outputs/edit.png
```

Score the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model nunchaku_flux_fill
```
