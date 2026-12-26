# FLUX.1 Kontext Dev FP8

The model runner uses ComfyUI to load 6chan's original FP8 diffusion checkpoint, BF16 text encoding and VAE. It applies the native Kontext resolution selection and uses the encoded input as both the reference and starting latent. The archived sampler used Euler with the simple schedule, 20 steps, guidance 2.5, CFG 1.0 and denoise 1.0. The launcher reuses the A100 CUDA 12.4 ComfyUI image.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux1_kontext_dev_fp8/run.sh \
  --image /workspace/tianyi/models/flux1_kontext_dev_fp8/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux1_kontext_dev_fp8
```

The checkpoint downloads from Hugging Face. The CLIP-L, T5 and VAE components download from their original ModelScope revision and are checked against the archived weight hashes. The FLUX.1 dev license applies to these weights. [6chan checkpoint](https://huggingface.co/6chan/flux1-kontext-dev-fp8/tree/0f93f8921068e0136987d3e5dae1cd7fee2753d8) · [Kontext components](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) · [Model license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/blob/main/LICENSE.md)

The archived A100 run `M000013-edit-38` generated and scored all 50 images. The ImgEdit Judge mean was **3.73/5 (0.746)**. Nineteen responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
