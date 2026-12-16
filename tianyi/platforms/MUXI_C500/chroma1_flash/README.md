# Chroma1 Flash on MetaX C500

[Chroma1 Flash](https://huggingface.co/lodestones/Chroma1-Flash) generates images from text. One C500 holds the FP16 transformer, VAE and T5 encoder. The T5 attention projections accumulate 1024 channels at a time in FP32 and round the running sum to FP16 between blocks.

## Inference

Build the shared image from the repository root and select your card. The first run downloads the checkpoint from Hugging Face.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/chroma1_flash/run.sh \
  --prompt 'A photo of a wooden bench beside a lake' \
  --seed 42 --output /outputs/bench.png
```

The [A100 configuration](../../../models/chroma1_flash/config.json) uses a CPU generator, 50 FlowMatch Euler steps, guidance 7.5 and shift 1 at 512 × 512.

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma1_flash
```

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts on CPU and reports the mean of the two category accuracies.
