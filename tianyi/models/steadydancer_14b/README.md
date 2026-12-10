# SteadyDancer 14B

Generate an 81-frame video from a reference image and aligned positive and negative pose sequences. The launch script uses four A100s with FSDP and Ulysses. It downloads the pinned SteadyDancer and Wan 2.1 components from Hugging Face.

Example inputs · [sample-poses.json](sample-poses.json) · [full-person.jpg](full-person.jpg) · [pose-jpg](pose-jpg/) · [pose-negative](pose-negative/)

```bash
GPU_ID=0,1,2,3 bash tianyi/models/steadydancer_14b/run.sh /workspace/tianyi/models/steadydancer_14b/sample-poses.json
```

The manifest is a JSON array with `image`, `positive`, `negative`, `prompt`, `seed`, and `output` for each case. Pose directories contain `0000.jpg` through `0080.jpg`.

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.steadydancer_davis.evaluate
```

See the [DAVIS evaluation](../../../evaluation/steadydancer_davis/) and [author implementation](https://github.com/MCG-NJU/SteadyDancer).
