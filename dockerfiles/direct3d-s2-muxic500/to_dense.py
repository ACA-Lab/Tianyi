"""Scatter occupied voxels into a channels-first dense tensor."""


def to_dense(feats, coords, spatial_range):
    dense = feats.new_zeros((*spatial_range, feats.size(-1)))
    dense[coords.long().unbind(1)] = feats
    return dense.permute(0, 4, 1, 2, 3)
