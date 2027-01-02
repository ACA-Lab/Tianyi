# Qualcomm SD 1.5 on MetaX C500

The CUDA pipeline for the Qualcomm model entry generates 512 × 512 images
with Stable Diffusion 1.5. Both platforms use the same FP16 encoder, UNet
and VAE, with 30 PNDM steps, guidance 7.5 and a CUDA seed. The first run
downloads the pinned Diffusers checkpoint.
[Qualcomm model card](https://huggingface.co/qualcomm/Stable-Diffusion-v1.5) ·
[Checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc)

## Inference

Run from the repository root with the [shared C500 image](../README.md#setup).
C500 tiles the UNet projections after loading the ModelScope checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/qai_sd15_cuda/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The evaluator uses the same 100 GenEval prompts and seeds as A100.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qai_sd15_cuda
```
