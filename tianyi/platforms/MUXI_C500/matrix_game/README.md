# Matrix-Game on MetaX C500

[Matrix-Game](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-1) predicts gameplay video from a starting image and a sequence of keyboard and mouse inputs. The C500 runner uses the [A100 sampler](../../../models/matrix_game/infer.py) with single-card FlashAttention and CPU offload. It downloads the [published weights](https://huggingface.co/Skywork/Matrix-Game) on first use.

## Inference

From the repository root, build the shared image and select the render node for your card. The first command after setup downloads the 15 starting images and creates an example job list.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash scripts/run_muxic500.sh --cpu -m evaluation.matrix_game_idm.evaluate \
  --prepare --work-dir /outputs/matrix-game
bash tianyi/platforms/MUXI_C500/matrix_game/run.sh --jobs /outputs/matrix-game/jobs.json
~~~

Each job gives the image and output paths inside the container, a seed and one pair of control rows per frame. Keyboard columns are forward, back, left, right, jump and attack. Mouse columns are vertical and horizontal offsets. Use 4n + 1 frames. The example writes 13-frame MP4 files to `outputs/matrix-game/generated` at 832 × 480 and 16 fps.

## Evaluation

Run the [15-pair action-control evaluation](../../../../evaluation/matrix_game_idm/). It prepares the inputs, generates clips and scores keyboard and camera actions with the author's inverse dynamics model.

~~~sh
python3 -m evaluation.matrix_game_idm.evaluate_MUXIC500
~~~
