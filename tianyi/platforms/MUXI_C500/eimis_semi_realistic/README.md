# EimisSemiRealistic v1.0 on MetaX C500

EimisSemiRealistic is a Stable Diffusion 1.5 model for semi-realistic illustrations. Both platforms use the published checkpoint's embedded CLIP weights and the author's 896 × 768 recipe with 20 DPM++ 2S a Karras steps and guidance 8. The text encoder, denoiser and decoder use FP16. A seeded CPU generator supplies the initial and ancestral noise. [Model weights and author recipe](https://huggingface.co/eimiss/EimisSemiRealistic/tree/843b45bf38c9fb56a402fc2b6843a79feb8b2a8a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/eimis_semi_realistic/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

C500 and A100 both scored **0.69375** on all 100 fixed GenEval prompts after aligning the inference settings. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model eimis_semi_realistic
```
