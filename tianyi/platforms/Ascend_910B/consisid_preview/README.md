# ConsisID-preview on Ascend 910B

The runner downloads the [model and face encoders](https://huggingface.co/BestWishYsh/ConsisID-preview/tree/950bc3f0902db44799e223a12ad972f9c52b341d). A [portrait](../../../models/consisid_preview/portrait.jpg) and a prompt produce 49 frames at 720 × 480 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/consisid_preview/run.sh \
    --reference /workspace/tianyi/models/consisid_preview/portrait.jpg \
    --prompt 'The person walks along a sunlit street.' --seed 42 --output /outputs/consisid.mp4
```

The [VBench evaluation](../../../../evaluation/consisid_vbench/) downloads the author's reference image and scores one clip across ten dimensions. The score measures video quality only.

```bash
python3 -m evaluation.consisid_vbench.evaluate_ascend910b
```
