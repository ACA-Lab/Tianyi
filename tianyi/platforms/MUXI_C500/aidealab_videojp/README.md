# AIdeaLab-VideoJP on MetaX C500

AIdeaLab-VideoJP uses the LLM-jp 1.8B text encoder, a CogVideoX transformer and
the CogVideoX 2B VAE. Both platforms use BF16, 25 Euler steps and guidance
2.5, producing 48 frames at 256 × 256 and 24 fps.
[Publisher checkpoint](https://huggingface.co/aidealab/AIdeaLab-VideoJP/tree/3e102dbfb8c956f7c4bd5c8df1dfbcc02f3bc43f)

## Inference

Build the shared C500 image and select the allocated render node. The first
run downloads the three model components from Hugging Face.
[C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/aidealab_videojp/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/videojp.mp4
```

## Evaluation

Both platforms use the same 15 VBench prompts and seeds 42–56. On C500, the
16 VBench dimensions are scored on CPU. The archived means were 0.385671
on C500 and 0.387223 on A100.
[VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model aidealab_videojp
```
