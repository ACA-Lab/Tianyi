# Matrix-Game 3.0 on MetaX C500

Matrix-Game 3.0 animates a reference image with keyboard and mouse controls. The shared A100 and C500 entry point uses the publisher's INT8 DiT and MG-LightVAE. It generates 57 frames at 896 × 512 and 17 fps in three denoising steps. C500 uses the MACA INT8 matrix multiply and the math backend for SDPA. [Source](https://github.com/SkyworkAI/Matrix-Game/tree/f670ea99f8e3fe13a80bcd1d4238a267ee595b1d/Matrix-Game-3) · [Weights](https://huggingface.co/Skywork/Matrix-Game-3.0/tree/382aa382a03cec057360755aa72c7735025770bb)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the pinned weights on first use.

Example input · [reference.jpg](../../../models/matrix_game_3/reference.jpg)

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/matrix_game_3/run.sh \
  --image /workspace/tianyi/models/matrix_game_3/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/matrix-game.mp4
```

The evaluator downloads the 15 frozen VBench I2V reference pairs, generates one clip per pair, and scores the nine dimensions used for A100. The sampler derives keyboard and mouse controls from the seed, so this protocol excludes camera motion. The INT8 retest scored **0.814476** on C500 and **0.803383** on A100. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model matrix_game_3
```
