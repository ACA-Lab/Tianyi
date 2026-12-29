# IDM-VTON on Ascend 910B

Pass a person, garment, clothing mask and DensePose image in that order. The runner downloads the [author pipeline](https://github.com/yisol/IDM-VTON/tree/0d5f3ec2d737487a9bb24e4100936ad254780383) and [weights](https://huggingface.co/yisol/IDM-VTON/tree/585a32e74aee241cbc0d0cc3ab21392ca58c916a) for noncommercial research.

```bash
inputs=/workspace/tianyi/models/idm_vton
bash tianyi/platforms/Ascend_910B/idm_vton/run.sh \
    --image "$inputs/avatar-person.jpg" "$inputs/example-shirt.png" \
            "$inputs/avatar-garment-mask.png" "$inputs/avatar-densepose.jpg" \
    --prompt "Short Sleeve Round Neck T-shirts" --seed 42 --output /outputs/tryon.png
```

Evaluate 50 [VITON-HD pairs](../../../../evaluation/viton_hd_edit/) at 768 × 1024. The pose encoder samples independently of `--seed`, so repeated runs can differ.

```bash
python3 -m evaluation.viton_hd_edit.evaluate_ascend910b --model idm_vton
```
