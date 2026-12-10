# OpenDalle on MetaX C500

OpenDalle is an SDXL checkpoint for text-to-image generation. C500 uses the
A100 loader with the same FP16 weights and Euler scheduler. The acceptance
run used 512 × 512 output, 50 steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/dataautogpt3/OpenDalle/tree/903212637ebf961e35f1bd85e7716d85e8212fa6)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/opendalle/run.sh \
  --prompt 'a red bicycle leaning against a brick wall' --seed 42 \
  --output /outputs/opendalle/bicycle.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.80000**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model opendalle
```
