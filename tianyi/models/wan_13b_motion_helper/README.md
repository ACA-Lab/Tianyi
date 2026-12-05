# Wan 1.3B Motion Helper

```sh
tianyi/models/wan_13b_motion_helper/run.sh --prompt "a person swimming in ocean" --output /outputs/motion.mp4
python3 -m evaluation.vbench_t2v.evaluate --model wan_13b_motion_helper
```

The A100 run applied the motion adapter at strength 1.0 to the author's epoch-10 Wan 1.3B checkpoint. Its rank-64 adapter records alpha 1 in safetensors metadata. The workflow uses 16 Euler steps at guidance 5 and flow shift 5, producing 81 frames at 832 × 480 and 16 fps. [Checkpoint](https://huggingface.co/NSFW-API/NSFW_Wan_1.3b/tree/4d8db25317335b4a0cfbefad9877b893f08dbc67) · [Adapter](https://huggingface.co/NSFW-API/NSFW_Wan_1.3b_motion_helper/tree/9a43ce2ecc58435e4158a2ddc5b6e5a91f7e3ff0)

Run `M001384-t2v-09` scored **0.352879148911599** on the 15 general text-to-video prompts across 16 VBench dimensions. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
