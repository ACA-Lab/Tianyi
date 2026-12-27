# MIT SVDQuant FLUX.1 Fill on Ascend 910B

Accept the [FLUX.1 Fill terms](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) and sign in to Hugging Face. The launcher downloads [MIT’s INT4 weights](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-fill-dev) and masks the whole image. Save your input as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/mit_svdq_int4_flux_fill/run.sh \
  --image /outputs/input.jpg --prompt 'A watercolor of a hilltop castle' \
  --seed 42 --output /outputs/edit.png
```

Run the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) edits at 1024 × 1024 and score them with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model mit_svdq_int4_flux_fill
```
