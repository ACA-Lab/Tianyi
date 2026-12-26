# DeepFloyd IF-II-M v1.0 on MetaX C500

Stage II upscales a 64 × 64 image to 256 × 256 using a text prompt. Both platforms use the FP16 weights, 50 steps, guidance 4, noise level 250 and a CPU seed. The pipeline keeps the original safety checker and watermarker enabled. Accept the checkpoint terms and set `HF_TOKEN` to a token with access. [Checkpoint and access](https://huggingface.co/DeepFloyd/IF-II-M-v1.0/tree/bf27a1d447ac5f13f47ac35fcacf2f628983581f)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait-64.png](../../../models/deepfloyd_if_ii_m_v1/portrait-64.png)

```sh
bash tianyi/platforms/MUXI_C500/deepfloyd_if_ii_m_v1/run.sh \
  --image /workspace/tianyi/models/deepfloyd_if_ii_m_v1/portrait-64.png \
  --prompt 'a portrait photograph of a person' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model deepfloyd_if_ii_m_v1
```

The 96 Commons portraits scored **25.605289 dB** on C500 and **25.600615 dB** on A100. The evaluator uses the same plain-text portrait prompt and measures full-frame RGB PSNR. [Dataset and scoring](../../../../evaluation/portrait_sr/README.md)
