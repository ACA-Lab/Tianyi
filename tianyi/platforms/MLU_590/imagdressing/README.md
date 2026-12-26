# IMAGDressing-v1 on MLU590

IMAGDressing-v1 transfers a reference garment to a person. Human parsing and OpenPose build the upper-body mask from the person image. The ControlNet inpainting pipeline runs in FP16 and returns a 512 × 640 image. The launcher downloads the pinned model, ControlNet and preprocessing weights from Hugging Face. [Author code](https://github.com/muzishen/IMAGDressing/tree/2e8a2bdc1ef46a6c07e6e30f71d70d85d10558d2) · [Checkpoint](https://huggingface.co/feishen29/IMAGDressing/tree/9f961daadf6ae13fbba5893e14d81acdf8d66627)

Example inputs · [avatar.png](../../../models/imagdressing/avatar.png) · [example-shirt.png](../../../models/imagdressing/example-shirt.png)

```bash
bash tianyi/platforms/MLU_590/imagdressing/run.sh \
  --image /workspace/tianyi/models/imagdressing/avatar.png \
          /workspace/tianyi/models/imagdressing/example-shirt.png \
  --seed 42 --output /outputs/dressed.png
```

```bash
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model imagdressing
```

The evaluation uses 50 unpaired VITON-HD examples. The author pipeline keeps its fixed text prompt and uses 50 DDIM steps at guidance 5. The Judge receives the source person, reference garment and generated result.
