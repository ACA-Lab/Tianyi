# LTXV Wallace and Gromit LoRA on MLU590

The Wallace and Gromit LoRA gives LTX-Video 13B 0.9.7-dev a clay animation style. The shared MLU590 image downloads the base checkpoint, style adapter and FP16 T5 encoder from Hugging Face. The workflow applies the adapter at strength 1 and generates 41 frames at 768 × 480 and 25 fps, with 30 Euler steps and CFG 3. [Publisher weights](https://huggingface.co/Cseti/LTXV-13B-LoRA-Wallace_and_Gromit-v1/tree/59522a09ad0529914e12b65863b35bffe29017df) · [Workflow](../../../models/ltxv_wallace_gromit/workflow.json)

## Inference

Denoising uses BF16 on MLU with two weight offload streams. The tiled VAE decodes on CPU in FP32.

```sh
bash tianyi/platforms/MLU_590/ltxv_wallace_gromit/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltxv_wallace_gromit/sample.mp4
```

## Evaluation

VBench checks that each of the 15 fixed prompts produced a 41-frame clip and runs the 16 judges on MLU590. AMT uses CPU grid sampling. The archived mean was **0.582597**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltxv_wallace_gromit
```
