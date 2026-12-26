# Open-Sora-Plan v1.3.0 on MetaX C500

Open-Sora-Plan generates a video from a text prompt. Both platforms use the
same v1.3.0 checkpoint, WFVAE and mT5-XXL encoder. Inference generates 33
frames at 640 × 352 and 18 fps with FP16 weights, 30 Euler ancestral steps
and guidance 7.5.
[Open-Sora-Plan checkpoint](https://huggingface.co/LanguageBind/Open-Sora-Plan-v1.3.0/tree/cd3b49a3500b98724bd01eb00bdae59f1c247750)

## Inference

Build the shared C500 image and set the allocated render node. The launcher
downloads the checkpoint and text encoder on first use.
[C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/open_sora_plan_v13/run.sh \
  --prompt 'A person swimming in the ocean.' --seed 42 --output /outputs/open-sora.mp4
```

## Evaluation

Both platforms use 15 fixed VBench prompts, seeds 42 through 56 and one
33-frame clip per prompt. The archived 16-dimension mean was **0.64500**
on C500 and **0.64203** on A100.
[VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model open_sora_plan_v13
```
