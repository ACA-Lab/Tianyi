# Epic Diffusion on MetaX C500

Epic Diffusion is a general-purpose Stable Diffusion checkpoint.
C500 shares the A100 FP16 weights and inference code. GenEval uses
512 × 512 output, 50 DPM-Solver multistep iterations, guidance 7.5
and a CPU generator.
[Published checkpoint](https://huggingface.co/johnslegers/epic-diffusion/tree/1e092ea9beb780df1f504ddde34fe78a13cb0fb9)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/epic_diffusion/run.sh \
  --prompt 'a photo of a mountain lodge under a starlit sky' --seed 42 \
  --output /outputs/epic_diffusion/lodge.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.66875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_diffusion
```
