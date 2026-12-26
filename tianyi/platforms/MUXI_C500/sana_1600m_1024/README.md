# SANA-1600M 1024px on MetaX C500

[SANA](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px)
generates 1024 × 1024 images from text. It uses BF16 for Gemma and the
transformer, FP32 for the DC-AE decoder and 20 flow DPM-Solver steps with
guidance 4.5. The runner decodes the native JPEG and saves an RGB PNG.

## Inference

Follow the [C500 setup](../README.md#setup). Prepare the shared
[noise table](../pyramid_flow_sd3/README.md#inference) and export the SANA
rounding tables once on an A100.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.sana_1600m_1024.capture
```

Place `sana.npz` and `a100-trig.npz` in `outputs/` on the C500 host.
The first run downloads the [checkpoint, text encoder and decoder](../../../models/sana_1600m_1024/config.json)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/sana_1600m_1024/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#sana-1600m-1024px-on-c500)
scores the first 100 prompts with seeds 42–141. The overall score averages
single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sana_1600m_1024
```
