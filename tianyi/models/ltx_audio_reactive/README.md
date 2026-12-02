# LTX 2.3 Audio Reactive

This image-to-video adapter combines the LTX 2.3 22B development model with a distilled LoRA at strength 0.5 and the Audio Reactive LoRA at strength 2.0. It uses a single A100, eight Euler ancestral CFG++ steps, CFG 4, and the frozen sigma schedule to generate 241 frames at 576 × 320 and 24 fps. The conditioning waveform is also muxed into the output. [Author model card](https://huggingface.co/100percentrobot/LTX-2.3-Audio-Reactive-LORA/blob/e4d82b5cdb4d59f4de70698aaf53424d186c9b04/README.md)

Run from the repository root. Place the conditioning image in `outputs/`, which the launcher mounts at `/outputs`. The first run retrieves four frozen weight files from Hugging Face, approximately 64 GB in total.

```bash
tianyi/models/ltx_audio_reactive/run.sh \
  --image /outputs/condition.jpg --prompt "a brown bear in the water with a fish in its mouth" \
  --seed 42 --output /outputs/ltx_audio_reactive/bear.mp4
```

For a batch, pass `--requests /outputs/requests.jsonl`. Each JSON line supplies `image`, `prompt`, `seed` and `output` as container paths or values. The adapter embeds the scene description into the four-phase audio-reactive prompt used for the A100 run.

The included file `reference_beat.wav` is the original project-generated instrumental fixture. It contains 241,000 mono samples of signed 16-bit PCM at 24 kHz, with bass hits every 0.5 seconds and hi-hat hits every 0.25 seconds. Its SHA-256 is `79ec348fd47c1b482783925281893c50f59d5740cafb7eedd8a90d325ee2b971`.

The author publishes the Audio Reactive LoRA under Apache-2.0. LTX weights and the LTXVideo plugin carry their respective LTX terms. The supplied Dockerfile obtains the ComfyUI server and the LTXVideo extension from their upstream sources and retains their license files. [LTX model license](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9) · [ComfyUI GPL-3.0](https://github.com/Comfy-Org/ComfyUI/blob/93810483a4739a1588236919a3128d3070244146/LICENSE) · [LTXVideo license](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/61ee82b23b18b6d7665c665bef47dbc270215f7d/LICENSE)

Run the full 15-video evaluation with `python3 evaluation/vbench_i2v/evaluate.py --model ltx_audio_reactive`. The archived mean across the ten VBench I2V dimensions was **0.78671**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)
