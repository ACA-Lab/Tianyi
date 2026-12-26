# FLUX.2 Klein KV 9B image editing

The scored run used two 40 GB A100s. The VAE and transformer stay on the first GPU, and the BF16 Qwen3 text encoder stays on the second. The original RGB fixture enters the native KV-aware pipeline as one image. Sampling requests 1024 × 1024, four steps and the fixture’s CUDA seed. The archived pipeline has no guidance-scale parameter.

Example input · [castle.jpg](castle.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/flux2_klein_kv_9b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_kv_9b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
GPU_ID=0,1 python3 evaluation/imgedit/evaluate.py --model flux2_klein_kv_9b_edit
```

The public weights require acceptance of the 9B license. All 22 pipeline files match the [scored ModelScope revision](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9b-kv/files?Revision=bf9f8b5b8c50896a8a2d6ecb0ef434a9ebb5465e). The model uses Diffusers 0.40.0 and Transformers 4.51.3. [Model revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv/tree/6c882f3fd7da58b360c43079d32affdc953d8670)

Archived run `M000236-edit-84` generated and scored all 50 images. Its ImgEdit Judge mean was **3.87/5 (0.774)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
