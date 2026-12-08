# Linaqruf Anything v3.0 on MetaX C500

This release generates anime-style images from text using the pruned FP16
single-file checkpoint and the CLIP text encoder used for the A100
reference. Both platforms generate 512 × 512 images with 20 PNDM steps,
guidance 7.5 and a CUDA seed. The first run downloads the checkpoint and
its text encoder.
[Checkpoint](https://huggingface.co/admruul/anything-v3.0) ·
[Text encoder](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c/text_encoder)

Run inference from the repository root with the shared MUXI C500 image.

```sh
bash tianyi/platforms/MUXI_C500/linaqruf_anything_v3_0/run.sh \
  --prompt 'an anime illustration of a train at dusk' --seed 42 \
  --output /outputs/anything-v3.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Both
platforms scored 0.66875 mean category accuracy.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model linaqruf_anything_v3_0
```
