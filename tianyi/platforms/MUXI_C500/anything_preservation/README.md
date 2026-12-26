# Anything-Preservation on MetaX C500

Anything-Preservation is a Stable Diffusion checkpoint for anime illustrations. C500 uses the same FP16 checkpoint, DPM-Solver Multistep scheduler, negative prompt, and sampling configuration as A100. The benchmark uses 512 × 640 output, 50 steps, and guidance 12. C500 enables MACA's compatibility mode for the seeded CUDA noise. [Published checkpoint](https://huggingface.co/AdamOswald1/Anything-Preservation/tree/cfdfefe3a6f357c1a47b5e9c49d551ea1fc49596)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/anything_preservation/run.sh \
  --prompt 'an anime illustration of a lantern festival' --seed 42 \
  --output /outputs/festival.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.60625** on C500 and **0.6250** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_preservation
```
