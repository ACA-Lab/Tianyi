# THUDM CogVideoX-2B on MetaX C500

[CogVideoX-2B](https://huggingface.co/zai-org/CogVideoX-2b) generates short
videos from text. The C500 launcher uses the [A100 configuration](../../../models/thudm_cogvideox_2b/config.json)
with FP16 weights, 50 DDIM steps and guidance scale 6. Each clip contains
49 frames at 720 × 480 and plays at 8 fps.

## Inference

Run from the repository root with the shared C500 image. The first run
downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/thudm_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/thudm_cogvideox_2b/sample.mp4
```

## Evaluation

Generate the same 15 clips as A100 and report the mean across
[16 VBench dimensions](../../../../evaluation/vbench_t2v/README.md).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model thudm_cogvideox_2b
```
