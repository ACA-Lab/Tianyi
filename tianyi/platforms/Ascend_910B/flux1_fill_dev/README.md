# FLUX.1 Fill Dev on Ascend 910B

Accept the [FLUX.1 Fill license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) and sign in with the Hugging Face CLI. The runner fills a white mask covering the entire frame at 1232 × 1632. Save your input as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/flux1_fill_dev/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux1_fill_dev
```
