# Sana 1.6B 512px on MLU590

[Sana](https://huggingface.co/Efficient-Large-Model/Sana_1600M_512px/tree/64023c8cac29e2f8a6eeac9f9ae3087015f63e20) generates 512 × 512 images from text. The [native sampler](https://github.com/NVlabs/Sana/blob/f9178744c096dcf2a2ea773da183e341bcbeb044/scripts/inference.py) uses 20 flow DPM-Solver steps, guidance 4.5 and flow shift 3. Gemma 2 runs in BF16, the denoiser in FP16 and DC-AE in FP32.

## Inference

The runner reads the [shared A100 tables](../chronoedit_14b/README.md#inference) and downloads the [three checkpoints](../../../models/sana_1600m_512/config.json) from Hugging Face. As on A100, it saves the native JPEG output as an RGB PNG.

```sh
bash tianyi/platforms/MLU_590/sana_1600m_512/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sana_1600m_512
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141. The CPU scorer averages the success rates for 80 single-object prompts and 20 two-object prompts.
