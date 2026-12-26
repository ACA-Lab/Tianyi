# LivePortrait author-example evaluation

The authors' 2024 example pairs portrait `s9.jpg` with motion template `d5.pkl`. The recorded run used seed 42 and generated 148 frames at 720 × 1280 and 30 fps. [Example assets](https://github.com/KlingAIResearch/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/assets/examples)

```bash
python3 evaluation/liveportrait/evaluate.py prepare --work-dir outputs/liveportrait
GPU_ID=0 tianyi/models/liveportrait/run.sh --source /outputs/liveportrait/s9.jpg --driving /outputs/liveportrait/d5.pkl --output-dir /outputs/liveportrait
scripts/run_a100.sh a100-cu124-liveportrait-score python evaluation/liveportrait/evaluate.py score --work-dir /outputs/liveportrait
```

The scorer locates the largest face in the source, takes the same crop from 15 evenly spaced generated frames, and averages grayscale SSIM across them. The archived value was **0.6328098635279985**. This single-pair appearance score uses the source portrait as its reference, so changes in pose and expression can lower it.

## MetaX C500

After building the shared C500 image and setting `MUXI_RENDER_DEVICE`,
run the same portrait and motion template with seed 42.

~~~sh
python3 -m evaluation.liveportrait.evaluate_MUXIC500
~~~

The default directory is `outputs/liveportrait-muxic500`. Its
`metrics.json` contains the 15 crop scores and their mean. The archived
C500 run scored **0.632608**. [C500 inference](../../tianyi/platforms/MUXI_C500/liveportrait/README.md)
