# LTX 2.3 Dev Q4_K_M on MLU590

This [LTX 2.3 workflow](../../../models/ltx23_dev_gguf/workflow.json) generates a 33-frame clip with audio at 576 × 320 and 24 fps. It uses [QuantStack’s Q4_K_M transformer](https://huggingface.co/QuantStack/LTX-2.3-GGUF/tree/4b420da2a92451eaeec5cd44e769007198acff88/LTX-2.3-dev), Gemma for text and the LTX 2.3 Dev checkpoint for the text projection and decoders.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [three pinned files](../../../models/ltx23_dev_gguf/config.json) from Hugging Face. Both platforms run 30 Euler ancestral CFG++ steps with the LTXV schedule and guidance 4. The sampler draws fresh noise between steps.

```sh
bash tianyi/platforms/MLU_590/ltx23_dev_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_dev_gguf/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos with seeds 42–56. The mean over 16 dimensions was **0.609243** on MLU590 and **0.629118** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_dev_gguf
```
