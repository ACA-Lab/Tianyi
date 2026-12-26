# Texture2Albedo v2

The albedo adapter runs on the distilled Klein 9B base with model CPU offload. Following the author's custom-prompt route, each original RGB image is resized to 1024 × 1024 and edited using its frozen ImgEdit instruction and CPU seed. The result is resized to the source dimensions before scoring. Generation used four steps, guidance 1, Diffusers 0.37.0 and Transformers 4.56.0. [Adapter revision](https://huggingface.co/paom/texture2albedo-v2/tree/49ecbbf34468ebe2c943eeaec24b4f14c62f2d49) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)

Example input · [warm-studio.jpg](warm-studio.jpg)

```sh
bash tianyi/models/texture2albedo_v2/run.sh \
  --image /workspace/tianyi/models/texture2albedo_v2/warm-studio.jpg \
  --prompt 'Remove shadows and recover the surface colors.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model texture2albedo_v2
```

Archived run `M001524-edit-04` scored 50 images on one A100. The ImgEdit Judge mean was **3.84/5 (0.768)**. The 15 responses that violated the rubric’s ordering constraint retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
