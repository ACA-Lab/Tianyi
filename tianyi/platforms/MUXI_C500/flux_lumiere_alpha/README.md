# FLUX.1 Lumière Alpha on MetaX C500

Lumière Alpha generates images from text using its own transformer and the FLUX.1-dev text encoders and VAE. The C500 launcher uses the A100 inference code. It loads the published FP8 checkpoint into FP16, runs 28 FlowMatch Euler steps at guidance scale 3.5 and decodes with an FP32 VAE. Both platforms use a CPU generator for the 1024 × 1024 output. [Lumière checkpoint](https://huggingface.co/aixonlab/flux.1-lumiere-alpha/tree/11735b8d6804fd12da2d1f3cb40e94ada5148709) · [FLUX.1-dev components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md). The first run downloads the required components.

```sh
bash tianyi/platforms/MUXI_C500/flux_lumiere_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lumiere_alpha/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_lumiere_alpha
```

Both platforms scored 0.8875 on the same 100 prompts. See the [GenEval guide](../../../../evaluation/geneval/README.md) for the detector and prompt set.
