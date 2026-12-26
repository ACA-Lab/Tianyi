# Leffa pose transfer on MLU590

Leffa generates a person in the pose of one reference with the appearance
of a second reference. It downloads the published pose-transfer checkpoint
and DensePose weights from a pinned Hugging Face revision. DensePose runs
on CPU and the 50-step FP16 diffusion runs on MLU590.
[Model and source](https://huggingface.co/franciszzj/Leffa/tree/61d3390f444506f052feedb0b243cd5369c29c89)

Example inputs · [dancer-pose-source.jpg](../../../models/leffa/dancer-pose-source.jpg) · [full-person.jpg](../../../models/leffa/full-person.jpg)

```bash
tianyi/platforms/MLU_590/leffa/run.sh \
  --image /workspace/tianyi/models/leffa/dancer-pose-source.jpg \
          /workspace/tianyi/models/leffa/full-person.jpg \
  --seed 42 --output /outputs/transfer.png
```

The evaluation uses the same 50 VITON-HD pairs as A100. Each person
provides the pose, and the person 25 places ahead supplies the appearance.
[VITON-HD protocol](../../../../evaluation/viton_hd_edit/README.md)

```bash
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model leffa
```
