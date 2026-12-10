# Leffa

Example inputs · [dancer-pose-source.jpg](dancer-pose-source.jpg) · [full-person.jpg](full-person.jpg)

```sh
tianyi/models/leffa/run.sh --image /workspace/tianyi/models/leffa/dancer-pose-source.jpg /workspace/tianyi/models/leffa/full-person.jpg --output /outputs/transfer.png
python3 -m evaluation.viton_hd_edit.evaluate --model leffa
```

The pose-transfer pipeline derives DensePose on the CPU from the first photograph and uses the second as the appearance reference. It renders 768 × 1024 images with 50 steps, guidance 2.5 and reference acceleration disabled. The 50 evaluation pairs use each VITON-HD person image as the pose source and the person 25 positions ahead in the same list as the appearance reference, wrapping at the end.

Run `M000690-edit-03` used one A100 and scored **2.30/5 (0.460)**. [Author code](https://github.com/franciszzj/Leffa/tree/05a259104b6927607776c7edb3e86b75406f20aa) · [Weights](https://huggingface.co/franciszzj/Leffa/tree/61d3390f444506f052feedb0b243cd5369c29c89) · [VITON-HD data](../../../evaluation/viton_hd_edit/README.md)
