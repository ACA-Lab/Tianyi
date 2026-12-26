# Hasbulla on MetaX C500

Hasbulla is a Stable Diffusion checkpoint fine-tuned for images of Hasbulla Magomedov. The C500 launcher shares the A100 inference entry point. Both use FP16 weights, 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/carlosabadia/hasbulla/tree/bcd04b63f2caf1e27e232fdeb86bb5aebef3fe02)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers files from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/hasbulla/run.sh \
  --prompt 'a photo of hasbulla sitting on a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval mean category accuracy on the same 100 prompts was **0.71875** on both platforms. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hasbulla
```
