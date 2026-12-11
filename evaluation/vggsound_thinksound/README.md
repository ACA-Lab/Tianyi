# ThinkSound on VGGSound

The benchmark uses 100 clips from the official [VGGSound](https://github.com/hche11/VGGSound) (2020) test split, which pairs real videos with audio-event labels. The fixture preserves the archived subset, including replacements made for unavailable source clips before evaluation. Both caption fields use the VGGSound category label.

The archived A100 run processed four 25-clip shards, one GPU per shard. The launcher below processes the same shards serially on the selected GPU. Inference uses the Light checkpoint, nine seconds of input, 24 Euler steps, CFG 5 and seed `42 +` the row's zero-based position in the official CSV. The mean audio–label cosine from [LAION CLAP](https://huggingface.co/laion/clap-htsat-unfused) was **0.2036733044**. This measures semantic alignment with the category label and follows the archived scoring protocol.

```bash
scripts/run_a100.sh a100-cu124-thinksound python -m evaluation.vggsound_thinksound.evaluate \
    --work-dir outputs/thinksound-vggsound
```

The evaluator downloads the source clips from YouTube. Pass `--input-dir` to use prepared clips named by fixture ID when source videos are unavailable or have changed. The fixture records the SHA-256 of each archived clip.

To score existing WAV files with the fixture IDs:

```bash
scripts/run_a100.sh a100-cu124-thinksound python -m evaluation.vggsound_thinksound.score \
    --audio-dir outputs/thinksound-vggsound/audio --output outputs/thinksound-vggsound/scores.json
```

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the assigned card and use the
[shared C500 image](../../dockerfiles/Dockerfile_MUXIC500). The same fixture and
generation settings are used. With both sets of WAV files scored on the CPU,
C500 measured 0.20125724 and A100 measured 0.20367362.

```sh
TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/thinksound:/opt/tianyi/thinksound/deps \
  bash scripts/run_muxic500.sh -m evaluation.vggsound_thinksound.evaluate_MUXIC500 \
    --work-dir /outputs/thinksound-vggsound
```
