# Klein 4B Outpaint LoRA

The runner makes a Lanczos thumbnail within 512 × 512, preserving aspect ratio. The dimensions of that thumbnail are passed to the pipeline. The model receives the prefix `Fill the green spaces according to the image` before the fixture prompt. The Judge sees the original instruction. Sampling uses BF16, model CPU offload, 8 steps, guidance 1.0 and a CPU seed. The pipeline uses Diffusers 0.37.0 and Transformers 4.56.0. The base pipeline files match the [scored release](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B/files?Revision=2bc2e0f64332317d1315dbc51d536f05b75df847). [Adapter revision](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora/tree/b11770ac6a3cf9325dcf81742c12b1c4e257880f) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Example input · [room-panorama-condition.png](room-panorama-condition.png)

```sh
bash tianyi/models/klein_outpaint_lora/run.sh \
  --image /workspace/tianyi/models/klein_outpaint_lora/room-panorama-condition.png \
  --prompt 'Extend the room on both sides.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_outpaint_lora
```

Archived run `M000626-edit-05` generated and scored all 50 images. Its ImgEdit Judge mean was **3.52/5 (0.704)**. The 18 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
