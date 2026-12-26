# FASHN VTON v1.5 on MLU590

FASHN VTON transfers a garment from a flat-lay photo to a person image.
It follows the person's pose with DWPose and uses the same 30-step BF16
recipe as A100. The try-on, pose and human parsing weights come from pinned
Hugging Face snapshots.
[Model and inference settings](https://huggingface.co/fashn-ai/fashn-vton-1.5)

Example inputs · [avatar-person.jpg](../../../models/fashn_vton_15/avatar-person.jpg) · [example-shirt.png](../../../models/fashn_vton_15/example-shirt.png)

```bash
tianyi/platforms/MLU_590/fashn_vton_15/run.sh \
  --image /workspace/tianyi/models/fashn_vton_15/avatar-person.jpg \
          /workspace/tianyi/models/fashn_vton_15/example-shirt.png \
  --seed 42 --output /outputs/tryon.png
```

VITON-HD uses the same 50 person-and-garment pairs and the ImgEdit Judge
protocol used on A100. [VITON-HD evaluation](../../../../evaluation/viton_hd_edit/README.md)

```bash
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model fashn_vton_15
```
