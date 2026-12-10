# DeepFloyd IF-II-L-v1.0

Stage II upscales a 64 × 64 RGB image to 256 × 256 using a text prompt. The pipeline loads the fp16 weights with CPU offload and keeps the IF safety checker and output watermarker enabled. Accept the checkpoint terms on Hugging Face and use an authorized account for the download. [Checkpoint and access](https://huggingface.co/DeepFloyd/IF-II-L-v1.0/tree/609476ce702b2d94aff7d1f944dcc54d4f972901)

Example input · [portrait-64.png](portrait-64.png)

```sh
bash tianyi/models/deepfloyd_if_ii_l_v1/run.sh --image /workspace/tianyi/models/deepfloyd_if_ii_l_v1/portrait-64.png --prompt 'a portrait photograph of a person' --seed 42 --output /outputs/upscaled.png
python3 evaluation/portrait_sr/evaluate.py --model deepfloyd_if_ii_l_v1
```

Run `M000476-portraits-20261107` used one A100, 50 steps, guidance 4 and noise level 250. The same plain-text portrait prompt was used for all 96 inputs with caption cleaning disabled. Each 512 × 512 crop was downsampled to a 256 × 256 reference, then to the 64 × 64 input. All outputs cleared both checks. Mean RGB PSNR was **25.600120 dB**. [Evaluation](../../../evaluation/portrait_sr/README.md)
