# Kiwi-Edit 5B

Example input · [road-motion.mp4](road-motion.mp4)

```sh
tianyi/models/kiwi_edit_5b/run.sh --video /workspace/tianyi/models/kiwi_edit_5b/road-motion.mp4 --prompt "Make the sky look like a watercolor painting." --output /outputs/edited.mp4
python3 -m evaluation.kiwi_loveu.evaluate
```

The archived A100 run used 50 steps in BF16 and passed `guidance_scale=5.0` and `tiled=True`. The pinned pipeline uses positive-prompt conditioning and the VAE's default decoding path. It used the target captions as prompts, kept the source FPS, and passed either 29 or 81 frames per video. [Author checkpoint and pipeline](https://huggingface.co/linyq/kiwi-edit-5b-instruct-reference-diffusers/tree/2760d8197b6bdb49181bce8cceb2da781568b766)

The 15-video LOVEU subset scored **19.243878913111804** on PickScore v1. [Evaluation protocol](../../../evaluation/kiwi_loveu/README.md)
