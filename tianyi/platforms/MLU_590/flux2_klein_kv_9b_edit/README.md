# FLUX.2 Klein KV 9B on MLU590

[FLUX.2 Klein KV 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv/tree/6c882f3fd7da58b360c43079d32affdc953d8670) edits an image from a text instruction and caches the reference image’s keys and values across denoising steps. Accept the model terms and run `hf auth login` on the host before the first download.

## Inference

Example input · [castle.jpg](../../../models/flux2_klein_kv_9b_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux2_klein_kv_9b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_kv_9b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/klein.png
```

One MLU590 holds the BF16 pipeline. The [A100 runner](../../../models/flux2_klein_kv_9b_edit/README.md) places the text encoder on a second card. Both generate a 1024 × 1024 image in four steps using a device-local generator.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_kv_9b_edit
```

The evaluator uses the same 50 images, instructions and seeds (42–91) as A100. The [ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored the 50 edits at **0.754** on MLU590 and **0.774** on A100.

Results go to `outputs/flux2_klein_kv_9b_edit/imgedit50-mlu590/metrics.json`.
