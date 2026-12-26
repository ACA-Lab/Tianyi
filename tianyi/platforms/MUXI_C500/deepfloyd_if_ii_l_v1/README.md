# DeepFloyd IF-II-L v1.0 on MetaX C500

Stage II uses a text prompt to upscale a 64 × 64 RGB image to 256 × 256. Both platforms use the FP16 checkpoint, 50 steps, guidance 4, noise level 250 and a CPU seed. The pipeline keeps the original safety checker and watermarker enabled. Accept the checkpoint terms and set `HF_TOKEN` to a token with access. [Checkpoint and access](https://huggingface.co/DeepFloyd/IF-II-L-v1.0/tree/609476ce702b2d94aff7d1f944dcc54d4f972901)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait-64.png](../../../models/deepfloyd_if_ii_l_v1/portrait-64.png)

```sh
bash tianyi/platforms/MUXI_C500/deepfloyd_if_ii_l_v1/run.sh \
  --image /workspace/tianyi/models/deepfloyd_if_ii_l_v1/portrait-64.png \
  --prompt 'a portrait photograph of a person' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model deepfloyd_if_ii_l_v1
```

On the same 96 Commons portraits, C500 scored **25.605570 dB** and A100 scored **25.600120 dB** in full-frame RGB PSNR. [Dataset and scoring](../../../../evaluation/portrait_sr/README.md)
