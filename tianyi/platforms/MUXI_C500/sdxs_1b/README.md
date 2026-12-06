# AiArtLab SDXS-1B on MetaX C500

AiArtLab SDXS-1B generates images from text using a Qwen 3.5 text encoder, a UNet and an asymmetric VAE. The C500 launcher uses the A100 inference code and enables MetaX's A100-compatible random generator. It downloads the pinned model from Hugging Face on first use. Both platforms use FP16, 40 FlowMatch Euler steps, guidance scale 5 and the same negative prompt for 1024 × 1408 images. [Model release](https://huggingface.co/AiArtLab/sdxs-1b/tree/8620c1fa44f0e539be67edecbe7802edf84a1105) · [Inference settings](../../../models/sdxs_1b/config.json)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MUXI_C500/sdxs_1b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxs_1b/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxs_1b
```

The accepted 100-prompt GenEval scores are 0.51875 on C500 and 0.54375 on A100. The [GenEval guide](../../../../evaluation/geneval/README.md) covers the prompt set and detector setup.
