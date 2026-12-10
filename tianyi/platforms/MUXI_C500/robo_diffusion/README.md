# Robo Diffusion on MetaX C500

Robo Diffusion is a Stable Diffusion checkpoint for robot illustrations. Both platforms load the same published weights with FP16 inference.
The shared pipeline uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and CPU-generated noise.
[Published checkpoint](https://huggingface.co/nousr/robo-diffusion/tree/f34081d7b345032399802bde14c8944dc582788f)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/robo_diffusion/run.sh \
  --prompt 'nousr robot, a small robot in a workshop' --seed 42 \
  --output /outputs/robo_diffusion/robot.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.63125** and A100 scored **0.65625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model robo_diffusion
```
