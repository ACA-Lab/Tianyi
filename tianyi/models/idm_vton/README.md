# IDM-VTON

The author pipeline takes a person, garment, clothing mask and DensePose image
in that order. The archived run used one A100, FP16, 768 × 1024, 30 steps and
guidance scale 2.0. The launcher uses the shared CUDA 12.4 image.

```bash
bash tianyi/models/idm_vton/run.sh \
    --image outputs/person.jpg outputs/shirt.jpg outputs/mask.png outputs/densepose.jpg \
    --prompt "Short Sleeve Round Neck T-shirts" --output outputs/tryon.png
python3 -m evaluation.viton_hd_edit.evaluate --model idm_vton
```

The 50 unpaired VITON-HD test cases use the original conditions and the
author's garment tags. ImgEdit Judge scored **3.53 / 5 = 0.706**. Its rubric
compares the output with the person and garment and treats the mask and
DensePose as inputs.

[Author code and license](https://github.com/yisol/IDM-VTON/tree/0d5f3ec2d737487a9bb24e4100936ad254780383) · [Checkpoint](https://huggingface.co/yisol/IDM-VTON/tree/585a32e74aee241cbc0d0cc3ab21392ca58c916a) · [VITON-HD dataset](https://github.com/shadow2496/VITON-HD)
