# SPO SDXL 4k-p 10ep on MetaX C500

[SPO SDXL](https://huggingface.co/SPO-Diffusion-Models/SPO-SDXL_4k-p_10ep)
is an SDXL text-to-image model tuned with step-aware preference optimization.
It uses the [A100 configuration](../../../models/spo_sdxl_4k_10ep/config.json)
for checkpoint selection and sampling.

## Inference

Build the [shared image](../README.md#setup) and select a card with
`MUXI_RENDER_DEVICE`. The first run downloads the Diffusers checkpoint
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/spo_sdxl_4k_10ep/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/spo_sdxl_4k_10ep/bench.png
```

The model and VAE use FP16. CLIP-L attention and selected UNet convolutions
accumulate in FP32. [schedule.json](schedule.json) holds the 160 sinusoidal
frequencies and 51 noise levels for the fixed 50-step Euler schedule.
Keeping these FP32 constants avoids differences in rounding across runtimes.

## Evaluation

Run the [100-prompt GenEval evaluation](../../../../evaluation/geneval/MUXI_C500.md#spo-sdxl-4k-p-10ep-on-c500).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model spo_sdxl_4k_10ep
```
