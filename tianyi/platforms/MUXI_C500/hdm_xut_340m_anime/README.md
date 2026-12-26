# HDM XUT 340M Anime on MetaX C500

[HDM XUT](https://huggingface.co/KBlueLeaf/HDM-xut-340M-anime) is a 340M-parameter
diffusion transformer for anime images. The C500 runner uses the A100 loader,
Qwen text encoder and 50-step FlowMatch sampler. It generates 512 × 512 images
with guidance 7.5 and an empty negative prompt. The transformer and text encoder
run in FP16 and the VAE decodes in FP32.

## Inference

[Build the shared image](../README.md#setup) and select one C500.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/hdm_xut_340m_anime/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
in one batch. Each prompt uses its own CPU noise seed from 42 to 141.
The XUT token selections share a separate random stream starting at 42,
so restarting midway changes the selections. To reproduce this comparison on
A100, call `torch.cuda.manual_seed(42)` once after loading the pipeline and
before generating the first image.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hdm_xut_340m_anime
```
