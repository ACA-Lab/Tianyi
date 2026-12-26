# FLUX.2 Klein Base 4B FP8 on Ascend 910B

Place `input.jpg` in `outputs/`. The runner loads the [base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) and [weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4b-fp8) with the [A100 settings](../../../models/flux2_klein_base_4b_fp8_edit/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux2_klein_base_4b_fp8_edit/run.sh --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --output /outputs/edit.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux2_klein_base_4b_fp8_edit
```
