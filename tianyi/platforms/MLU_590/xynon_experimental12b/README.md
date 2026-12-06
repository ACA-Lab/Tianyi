# Xynon Experimental12b on MLU590

Experimental12b is a text-to-image checkpoint based on Stable Diffusion 1.5. The MLU590 and A100 launchers share the same checkpoint, sampler and CPU seed generator. They produce 512 × 512 images with 50 PNDM steps, guidance 7.5 and FP32 VAE decoding. [Checkpoint](https://huggingface.co/Xynon/models-moved/blob/727433b700966a42d5cb8681a11f326d38db5eff/experimentals/experimental12b.safetensors) · [Shared settings](../../../models/xynon_experimental12b/config.json)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the checkpoint and SD1.5 configuration from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/xynon_experimental12b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/xynon_experimental12b/bench.png
```

## Evaluation

GenEval runs 100 prompts on MLU590 and scores the images on CPU. The archived MLU run scored **0.725**, with 72/80 single-object and 11/20 two-object prompts correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xynon_experimental12b
```
