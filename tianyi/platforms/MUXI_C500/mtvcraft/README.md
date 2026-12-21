# MTVCraft on MetaX C500

MTVCraft generates a talking video from a speech recording and a text prompt.
This entry runs the [single-speaker model](https://huggingface.co/BAAI/MTVCraft/tree/ba648ae640757dcf86969af61aa95905d18c4bb7)
at 720 × 480 and 24 fps. It uses BF16, 20 sampling steps and dynamic guidance
with scale 6. The accompaniment and music tracks are silent.

## Inference

[Build the shared image](../README.md#setup). The sampler uses the same
[A100 rounding table](../pyramid_flow_sd3/README.md#inference) as Pyramid-Flow.
Place `a100-trig.npz` and a mono 16-bit PCM recording at 16 kHz in `outputs/`.
The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/mtvcraft/run.sh \
  --speech /outputs/speech.wav --seed 188 \
  --prompt 'A man speaks in a warmly lit room while facing the camera.' \
  --output /outputs/mtvcraft.mp4
```

## Evaluation

[MTVCraft VBench](../../../../evaluation/mtvcraft_vbench/README.md) uses
2.1 seconds of speech from the author's example. The ten video dimensions
averaged 0.647467 on A100 and 0.641945 on C500 for this 51-frame clip.

```sh
python3 -m evaluation.mtvcraft_vbench.evaluate_MUXIC500
```
