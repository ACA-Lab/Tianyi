# Klein 4B Object Remove LoRA

```sh
python3 evaluation/imgedit/evaluate.py --model klein_object_remove_lora
```

The runner makes a Lanczos thumbnail within 512 × 512, preserving aspect ratio. The dimensions of that thumbnail are passed to the pipeline. The model receives the prefix `Remove the highlighted object from the scene` before the fixture prompt. The Judge sees the original instruction. Sampling uses BF16, model CPU offload, 8 steps, guidance 1.0 and a CPU seed. The pipeline uses Diffusers 0.37.0 and Transformers 4.56.0. The base pipeline files match the [scored release](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B/files?Revision=2bc2e0f64332317d1315dbc51d536f05b75df847). [Adapter revision](https://huggingface.co/fal/flux-2-klein-4B-object-remove-lora/tree/0e3f58790356bf1319b263fc56b333c294b42ff7) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Archived run `M000625-edit-12` generated and scored all 50 images. Its ImgEdit Judge mean was **3.74/5 (0.748)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
