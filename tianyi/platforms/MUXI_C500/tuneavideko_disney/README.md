# Tune-A-VideKO Disney on MetaX C500

[Tune-A-VideKO Disney](https://huggingface.co/kyujinpy/Tune-A-VideKO-disney/tree/74f1980cbebb508571ff8cc878897c7341b59474)
uses a temporal U-Net to generate short animated clips from text. The first
run downloads the checkpoint from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned card. Place the shared
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) at
`outputs/a100-trig.npz` to reproduce the initial noise.

The [A100 configuration](../../../models/tuneavideko_disney/config.json)
uses FP16, 50 PNDM steps and guidance 7.5. Each clip has 14 frames at
512 × 512 and 8 fps.

```sh
bash tianyi/platforms/MUXI_C500/tuneavideko_disney/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with
seeds 42–56. The mean across 16 dimensions was **0.525665** on C500
and **0.540191** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideko_disney
```
