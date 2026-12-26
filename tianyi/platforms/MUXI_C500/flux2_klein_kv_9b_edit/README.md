# FLUX.2 Klein KV 9B on MetaX C500

Klein KV edits an image from a text instruction. It caches the reference image on the first step and reuses it for the remaining three. The [A100 pipeline](../../../models/flux2_klein_kv_9b_edit/infer.py) keeps the BF16 transformer and VAE on the first card and the text encoder on the second.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), accept the [9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv) and set `HF_TOKEN` for the download. Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the two allocated render nodes.

Example input · [castle.jpg](../../../models/flux2_klein_kv_9b_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_kv_9b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_kv_9b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/sketch.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with device seeds 42–91. Each call takes the original RGB image and requests a 1024 × 1024 output.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_kv_9b_edit
```
