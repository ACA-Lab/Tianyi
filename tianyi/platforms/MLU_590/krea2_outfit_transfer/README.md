# Krea 2 Outfit Transfer on MLU590

The first image supplies the person and the second supplies the garment.
The launcher uses the Krea 2 Turbo base with the Ostris reference-edit pipeline
and the Outfit Transfer LoRA. The launcher downloads the base weights from
Krea’s official ModelScope repository and verifies their SHA-256. The preset uses 768 × 1152, eight FlowMatch Euler steps,
guidance 0, and a CPU random generator. The model runs on MLU and keeps idle
components in CPU memory.
[Base](https://modelscope.cn/models/krea/Krea-2-Turbo) · [Adapter](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer/tree/827dab8588b6cb261cf9ae580c417bc068740b7f) · [Pipeline](https://huggingface.co/ostris/Krea2OstrisEdit/tree/f7c8fb245171282be356f9fb00e9710dc1830042)

Example inputs · [avatar-person.jpg](../../../models/krea2_outfit_transfer/avatar-person.jpg) · [example-shirt.png](../../../models/krea2_outfit_transfer/example-shirt.png)

```sh
bash tianyi/platforms/MLU_590/krea2_outfit_transfer/run.sh \
  --image /workspace/tianyi/models/krea2_outfit_transfer/avatar-person.jpg \
          /workspace/tianyi/models/krea2_outfit_transfer/example-shirt.png \
  --prompt 'Dress the person in the reference shirt.' \
  --seed 42 --output /outputs/edited.png
```

The evaluator uses the 50 archived VITON-HD pairs. ImgEdit Judge sees the
person, garment, and output in that order.
[Data preparation](../../../../evaluation/viton_hd_edit/README.md)

```sh
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model krea2_outfit_transfer
```
