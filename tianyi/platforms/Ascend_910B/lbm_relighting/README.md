# LBM Relighting on Ascend 910B

The runner downloads [LBM](https://huggingface.co/jasperai/LBM_relighting) and the [SDXL backbone](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0). It relights a composite image in one step.

```bash
bash tianyi/platforms/Ascend_910B/lbm_relighting/run.sh --image tianyi/models/lbm_relighting/composite.jpg --output /outputs/relit.png
```

Only the judge reads the instructions for the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) examples.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model lbm_relighting
```
