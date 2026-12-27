# Leffa on Ascend 910B

[Leffa](https://huggingface.co/franciszzj/Leffa) takes the pose from the first photo
and the appearance from the second. DensePose runs on CPU.

```bash
bash tianyi/platforms/Ascend_910B/leffa/run.sh \
    --image /workspace/tianyi/models/leffa/dancer-pose-source.jpg \
            /workspace/tianyi/models/leffa/full-person.jpg \
    --output /outputs/transfer.png
```

The 50 [VITON-HD](../../../../evaluation/viton_hd_edit/README.md) pairs use the
person 25 places ahead as the appearance reference, wrapping at the end.

```bash
python3 -m evaluation.viton_hd_edit.evaluate_ascend910b --model leffa
```
