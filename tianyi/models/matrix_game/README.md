# Matrix-Game

Matrix-Game generates gameplay videos from an initial image and per-frame keyboard and mouse controls. The runner loads the original Matrix-Game checkpoint from Hugging Face and uses one A100 with CPU offload. [Checkpoint](https://huggingface.co/Skywork/Matrix-Game) · [Author code](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-1)

Each job specifies an input image, output video and control rows. Keyboard columns are forward, back, left, right, jump and attack. Mouse rows use the author's vertical and horizontal offsets. Supply a row per frame for a total of 4n+1 frames.

Example inputs · [sample-jobs.json](sample-jobs.json) · [road.jpg](road.jpg)

```bash
GPU_ID=0 tianyi/models/matrix_game/run.sh --jobs /workspace/tianyi/models/matrix_game/sample-jobs.json
```

The [evaluation](../../../evaluation/matrix_game_idm/) prepares a complete example jobs file.
