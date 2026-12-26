# DeepFloyd IF-II-L-v1.0 on MLU590

DeepFloyd IF Stage II uses a caption to upscale a 64 × 64 image to 256 × 256. The runner loads the FP16 weights from the pinned [Hugging Face checkpoint](https://huggingface.co/DeepFloyd/IF-II-L-v1.0/tree/609476ce702b2d94aff7d1f944dcc54d4f972901) and runs the active pipeline components on MLU with CPU offload. Accept the checkpoint terms and set `HF_TOKEN` before the first download.

Example input · [portrait-64.png](../../../models/deepfloyd_if_ii_l_v1/portrait-64.png)

```sh
bash tianyi/platforms/MLU_590/deepfloyd_if_ii_l_v1/run.sh \
  --image /workspace/tianyi/models/deepfloyd_if_ii_l_v1/portrait-64.png \
  --prompt 'a portrait photograph of a person' \
  --seed 42 --output /outputs/upscaled.png
```

```sh
python3 evaluation/portrait_sr/evaluate_MLU590.py --model deepfloyd_if_ii_l_v1
```

The [Commons portrait evaluation](../../../../evaluation/portrait_sr/) measures full-frame RGB PSNR across 96 portraits. It uses the same 50 steps, guidance 4, and noise level 250 as A100.
