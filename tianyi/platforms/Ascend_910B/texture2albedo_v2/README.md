# Texture2Albedo v2 on Ascend 910B

The runner downloads [FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and the [albedo LoRA](https://huggingface.co/paom/texture2albedo-v2). It edits a 1024×1024 copy and restores the original dimensions.

```bash
bash tianyi/platforms/Ascend_910B/texture2albedo_v2/run.sh \
  --image /workspace/docs/examples/bench.jpg \
  --prompt 'Remove shadows and recover the surface colors.' \
  --seed 42 --output /outputs/albedo.png
```

Score all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model texture2albedo_v2
```
