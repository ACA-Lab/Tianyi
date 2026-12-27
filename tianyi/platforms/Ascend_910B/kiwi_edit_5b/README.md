# Kiwi-Edit 5B on Ascend 910B

Edit the sample clip with the [5B checkpoint](https://huggingface.co/linyq/kiwi-edit-5b-instruct-reference-diffusers). The output keeps the source frame rate.

```sh
bash tianyi/platforms/Ascend_910B/kiwi_edit_5b/run.sh --video /workspace/tianyi/models/kiwi_edit_5b/road-motion.mp4 --prompt "Make the sky look like a watercolor painting." --output /outputs/edited.mp4
```

The [LOVEU evaluation](../../../../evaluation/kiwi_loveu/) downloads 15 clips, edits each with its target caption and scores all 695 frames with PickScore and CLIP.

```sh
python3 -m evaluation.kiwi_loveu.evaluate_ascend910b
```
