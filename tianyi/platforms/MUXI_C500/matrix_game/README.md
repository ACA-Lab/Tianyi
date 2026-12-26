# Matrix-Game on MetaX C500

[Matrix-Game](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-1) predicts gameplay video from a starting image and a sequence of keyboard and mouse inputs. The C500 runner uses the [A100 sampler](../../../models/matrix_game/infer.py) with single-card FlashAttention and CPU offload. It downloads the [published weights](https://huggingface.co/Skywork/Matrix-Game) on first use.

## Inference

From the repository root, [build the shared image](../README.md#setup) and select the render node for your card.

Example inputs · [sample-jobs.json](../../../models/matrix_game/sample-jobs.json) · [road.jpg](../../../models/matrix_game/road.jpg)

~~~sh
bash tianyi/platforms/MUXI_C500/matrix_game/run.sh \
  --jobs /workspace/tianyi/models/matrix_game/sample-jobs.json
~~~

Each job gives the image and output paths inside the container, a seed and one pair of control rows per frame. Keyboard columns are forward, back, left, right, jump and attack. Mouse columns are vertical and horizontal offsets. Use 4n + 1 frames. The sample job writes a 17-frame clip to `outputs/matrix-game.mp4` at 832 × 480 and 16 fps.

## Evaluation

Run the [15-pair action-control evaluation](../../../../evaluation/matrix_game_idm/). It prepares the inputs, generates clips and scores keyboard and camera actions with the author's inverse dynamics model.

~~~sh
python3 -m evaluation.matrix_game_idm.evaluate_MUXIC500
~~~
