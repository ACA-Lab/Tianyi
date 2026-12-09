# Epic Diffusion v1.1 on MetaX C500

Epic Diffusion v1.1 is a general-purpose Stable Diffusion checkpoint.
C500 shares the A100 FP16 weights and inference code. GenEval uses
512 × 512 output, 50 DPM-Solver multistep iterations, guidance 7.5
and a CPU generator.
[Published checkpoint](https://huggingface.co/johnslegers/epic-diffusion-v1.1/tree/4419b359ffa4121c5b19de88756c301988b8f00a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/epic_diffusion_v1_1/run.sh \
  --prompt 'a photo of a mountain lodge under a starlit sky' --seed 42 \
  --output /outputs/epic_diffusion_v1_1/lodge.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.675**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_diffusion_v1_1
```
