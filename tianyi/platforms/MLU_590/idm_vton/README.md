# IDM-VTON on MLU590

IDM-VTON transfers a reference garment onto a person using a clothing mask and a DensePose condition. The author pipeline runs on one MLU590 in FP16 at 768 × 1024 with 30 DDPM steps and guidance 2.0. [Author code and license](https://github.com/yisol/IDM-VTON/tree/0d5f3ec2d737487a9bb24e4100936ad254780383) · [Checkpoint](https://huggingface.co/yisol/IDM-VTON/tree/585a32e74aee241cbc0d0cc3ab21392ca58c916a)

Use the shared `tianyi:mlu590-comfyui` image built from `dockerfiles/Dockerfile_MLU590`.

Example inputs · [avatar-person.jpg](../../../models/idm_vton/avatar-person.jpg) · [example-shirt.png](../../../models/idm_vton/example-shirt.png) · [avatar-garment-mask.png](../../../models/idm_vton/avatar-garment-mask.png) · [avatar-densepose.jpg](../../../models/idm_vton/avatar-densepose.jpg)

```sh
tianyi/platforms/MLU_590/idm_vton/run.sh \
  --image /workspace/tianyi/models/idm_vton/avatar-person.jpg \
          /workspace/tianyi/models/idm_vton/example-shirt.png \
          /workspace/tianyi/models/idm_vton/avatar-garment-mask.png \
          /workspace/tianyi/models/idm_vton/avatar-densepose.jpg \
  --prompt 'Short Sleeve Round Neck T-shirts' \
  --output /outputs/tryon.png
```

```sh
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model idm_vton
```

The evaluation downloads the original 50 unpaired test cases and uses the same garment descriptions and ImgEdit rubric as A100. The generated images and scores are written under `outputs/idm_vton/viton_hd_edit50-mlu590/`. [VITON-HD data](https://github.com/shadow2496/VITON-HD)
