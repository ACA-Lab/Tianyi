"""Round BF16 weights to the 64-value NF4 blocks used by FastMochi."""

import torch

# The bitsandbytes 0.45.5 CUDA decision tree uses fixed FP32 cutoffs.
# Averaging adjacent levels changes some of the cutoffs by one ULP.
THRESHOLDS = torch.tensor(
    [
        -0.8480964303016663,
        -0.6106328964233398,
        -0.4599952697753906,
        -0.33967941999435425,
        -0.23460739850997925,
        -0.13791173696517944,
        -0.045525018125772476,
        0.03979014977812767,
        0.1202552542090416,
        0.2035212516784668,
        0.2920137643814087,
        0.3893125355243683,
        0.5016633868217468,
        0.6427869200706482,
        0.8614783883094788,
    ],
    dtype=torch.float32,
)
LEVELS = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


@torch.no_grad()
def round_to_nf4(weight):
    for blocks in weight.view(-1, 64).split(65536):
        values = blocks.float()
        scale = values.abs().amax(dim=1, keepdim=True)
        # The CUDA comparisons all take the lower branch for a zero block.
        values.mul_(scale.reciprocal()).masked_fill_(scale == 0, -1)
        codes = torch.bucketize(values, THRESHOLDS, out_int32=True)
        blocks.copy_(LEVELS[codes] * scale)
