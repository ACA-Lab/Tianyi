# Klein 4B Zoom LoRA

The runner makes a Lanczos thumbnail within 512 × 512, preserving aspect ratio. The dimensions of that thumbnail are passed to the pipeline. The model receives the prefix `Zoom into the red highlighted area` before the fixture prompt. The Judge sees the original instruction. Sampling uses BF16, model CPU offload, 8 steps, guidance 1.0 and a CPU seed. The pipeline uses Diffusers 0.37.0 and Transformers 4.56.0. The base pipeline files match the [scored release](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B/files?Revision=2bc2e0f64332317d1315dbc51d536f05b75df847). [Adapter revision](https://huggingface.co/fal/flux-2-klein-4B-zoom-lora/tree/319512a7563ffc17845414bd8ca93a0a462aa21b) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Example input · [marked-sign.png](marked-sign.png)

```sh
bash tianyi/models/klein_zoom_lora/run.sh \
  --image /workspace/tianyi/models/klein_zoom_lora/marked-sign.png \
  --prompt 'Zoom in on the red sign.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_zoom_lora
```

Archived run `M000628-edit-09` generated and scored all 50 images. Its ImgEdit Judge mean was **3.87/5 (0.774)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
