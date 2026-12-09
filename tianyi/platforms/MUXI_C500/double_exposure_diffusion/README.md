# Double Exposure Diffusion on MetaX C500

Double Exposure Diffusion is a Stable Diffusion checkpoint for layered
double-exposure images. C500 shares the A100 FP16 weights and inference.
GenEval uses 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU seeds.
[Published checkpoint](https://huggingface.co/joachimsallstrom/Double-Exposure-Diffusion/tree/09345645f60a85a46cc554e6c2fe5d49fd704966)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/double_exposure_diffusion/run.sh \
  --prompt 'a double exposure of a mountain landscape and a bird silhouette' --seed 42 \
  --output /outputs/double_exposure_diffusion/mountains.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.6375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model double_exposure_diffusion
```
