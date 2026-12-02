# SANA-Video 2B 480p

The transformer and Gemma 2 text encoder use BF16. The Wan VAE uses FP32 and 512-pixel tiles. The evaluation used 50 steps, guidance 6 and 832 × 480 video at 16 fps. [Checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers/tree/db5f398b13ca086d09a50ce156c20527773841b1)

```sh
bash tianyi/models/sana_video_2b_480p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sana_video_2b_480p/sample.mp4
```

Run `M000567-t2v-12` produced 15 decodable videos of 81 frames each. Its mean over the 16 VBench dimensions was **0.755928**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model sana_video_2b_480p
```
