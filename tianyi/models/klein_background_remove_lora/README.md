# Klein 4B Background Remove LoRA

Each full RGB fixture enters the pipeline at its native dimensions. The pipeline chooses its output geometry. The model receives the prefix `Remove the background from the image` before the fixture prompt. The Judge sees the original instruction. Sampling uses BF16, model CPU offload, 8 steps, guidance 1.0 and a CPU seed. The pipeline uses Diffusers 0.37.0 and Transformers 4.56.0. The base pipeline files match the [scored release](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B/files?Revision=2bc2e0f64332317d1315dbc51d536f05b75df847). [Adapter revision](https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora/tree/ebfee4be9a3e431b4832712a0da43c815d6bb127) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/klein_background_remove_lora/run.sh \
  --image /workspace/tianyi/models/klein_background_remove_lora/portrait.jpg \
  --prompt 'Isolate the person from the background.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_background_remove_lora
```

Archived run `M000624-edit-11` generated and scored all 50 images. Its ImgEdit Judge mean was **2.56/5 (0.512)**. The 6 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
