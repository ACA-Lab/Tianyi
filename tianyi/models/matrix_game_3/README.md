# Matrix-Game 3.0

Example input · [reference.jpg](reference.jpg)

```sh
tianyi/models/matrix_game_3/run.sh --image /workspace/tianyi/models/matrix_game_3/reference.jpg --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/matrix-game.mp4
python3 -m evaluation.vbench_i2v.evaluate --model matrix_game_3 --expected-frames 57
```

The archived run used one A100 per clip with INT8 DiT, SDPA, and compiled MG-LightVAE at 0.5 pruning. The author sampler center-crops the input and generates 57 frames at 896 × 512 and 17 fps in three steps. The author HUD and cursor remain visible. [Source](https://github.com/SkyworkAI/Matrix-Game/tree/f670ea99f8e3fe13a80bcd1d4238a267ee595b1d/Matrix-Game-3) · [Weights](https://huggingface.co/Skywork/Matrix-Game-3.0/tree/382aa382a03cec057360755aa72c7735025770bb)

The 15 frozen image/prompt pairs scored **0.8033829262876883** across nine VBench I2V dimensions. Camera motion is excluded because the author sampler derives keyboard and mouse input from the seed independently of the prompt. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
