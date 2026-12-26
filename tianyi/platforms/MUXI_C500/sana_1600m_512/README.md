# SANA-1600M 512px on MetaX C500

SANA-1600M generates images from text with a diffusion transformer, a Gemma 2 text encoder and a DC-AE decoder. Both platforms use the same public weights, an FP16 denoiser, a BF16 text encoder and FP32 decoding. The native sampler uses 20 flow DPM-Solver steps, guidance 4.5 and a GPU seed at 512 × 512. [Published checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_1600M_512px/tree/64023c8cac29e2f8a6eeac9f9ae3087015f63e20)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sana_1600m_512/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sana_1600m_512/bench.png
```

The inference entry point decodes the native JPEG to the requested PNG. Both platforms scored 0.94375 across the same 100 [GenEval prompts](../../../../evaluation/geneval/README.md).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sana_1600m_512
```
