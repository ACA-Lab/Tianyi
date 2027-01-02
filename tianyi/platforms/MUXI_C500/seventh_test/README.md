# 7th Test on MetaX C500

[7th Test](https://huggingface.co/syaimu/7th_test/tree/8ad38905b6e2a7b9aea080ff04548ab96dd859dd)
is a Stable Diffusion checkpoint for anime illustrations.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/seventh_test/run.sh \
  --prompt 'a mountain railway at sunset, anime landscape, warm colors' --seed 42 \
  --output /outputs/seventh_test/sample.png
```

The runner uses 25 DPM++ 2M Karras steps, guidance 7 and a weighted negative prompt. The text encoder and UNet use FP16, and the VAE decodes in FP32. A CPU generator supplies the initial noise for 512 × 512 images.

C500 reuses [7th Test’s prompt weighting](../../../models/seventh_test/infer.py)
with causal CLIP attention and fixed FP16 blocks in the UNet.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seventh_test
```
