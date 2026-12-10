# AbsoluteReality on MetaX C500

AbsoluteReality is a Stable Diffusion checkpoint for generating photorealistic
images from text. C500 uses the A100 loader with the pinned Lykon weights,
FP16 inference, and 50 PNDM steps at 512 × 512 with guidance 7.5.
[Published checkpoint](https://huggingface.co/Lykon/AbsoluteReality/tree/df7c3efce8f54d02cf73a21fcecd908a0fde2898)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/absolute_reality/run.sh \
  --prompt 'a photograph of a brick house after rain' --seed 42 \
  --output /outputs/absolute_reality/house.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.87500** and A100 scored **0.85000**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model absolute_reality
```
