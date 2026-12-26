# Kontext Make Person Real on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the [LoRA](https://huggingface.co/fofr/kontext-make-person-real) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/kontext_make_person_real/run.sh --image /outputs/input.jpg --prompt 'Keep the face and pose.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model kontext_make_person_real
```
