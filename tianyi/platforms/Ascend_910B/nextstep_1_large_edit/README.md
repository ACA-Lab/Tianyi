# NextStep-1-Large-Edit on Ascend 910B

The runner downloads [NextStep-1-Large-Edit](https://huggingface.co/stepfun-ai/NextStep-1-Large-Edit/tree/bac0d9ff590906759a41292124c3b7fe6979b689) and crops the input to 512 × 512.

```sh
tianyi/platforms/Ascend_910B/nextstep_1_large_edit/run.sh \
  --image /workspace/tianyi/models/nextstep_1_large_edit/castle.jpg \
  --prompt "Turn the castle into a clay model." --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model nextstep_1_large_edit
```

[ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit) scored the 50 edits **0.670** (A100 **0.678**).
