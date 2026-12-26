"""Bounded right-search emission of the original dense tile Gaussian IDs."""

import torch

BLOCK = 262144
PREFIX_PAGE = 245760
CNNL_INT32_LIMIT = 2**24 - 1  # Search values must be strictly below this bound.
MAX_I32 = 2**31 - 1


def expand_prefix_indices(prefix, total):
    """Emit int64 IDs on-device for a nonnegative inclusive int64 counts scan.

    The caller supplies its original last-prefix scalar as total. For a slot
    j in [0,total), the right insertion point is the first prefix > j.
    """
    if prefix.ndim != 1 or prefix.dtype != torch.int64:
        raise ValueError("Expected a one-dimensional int64 inclusive scan")
    if prefix.device.type not in ("cpu", "mlu"):
        raise ValueError("Expected CPU validation or MLU execution")
    if type(total) is not int or not 0 <= total <= MAX_I32 or prefix.numel() > MAX_I32:
        raise ValueError(
            "Scan or output length exceeds the supported int32 index range"
        )
    if total and not prefix.numel():
        raise ValueError("A nonempty output requires a nonempty prefix")
    ids = prefix.new_empty(total)
    if total == 0:
        return ids

    # CNNL limits each 1-D search sequence to fewer than 256458 entries.
    # A page owns slots [previous page end, this page end); trailing equal
    # prefixes have no slots. Only the page ends cross to host for scheduling.
    ends = (
        prefix[PREFIX_PAGE - 1 : -1 : PREFIX_PAGE].tolist()
        if prefix.numel() > PREFIX_PAGE
        else []
    )
    ends.append(total)
    lookup_dtype = torch.int32 if total < CNNL_INT32_LIMIT else torch.int64
    first_slot = 0
    for page, last_slot in enumerate(ends):
        page_base = page * PREFIX_PAGE
        if first_slot == last_slot:
            continue
        page_length = min(PREFIX_PAGE, prefix.numel() - page_base)
        boundaries = prefix.narrow(0, page_base, page_length).to(lookup_dtype)
        for start in range(first_slot, last_slot, BLOCK):
            length = min(BLOCK, last_slot - start)
            slots = torch.arange(
                start, start + length, device=prefix.device, dtype=lookup_dtype
            )
            block_ids = torch.searchsorted(
                boundaries, slots, out_int32=True, right=True
            )
            if page_base:
                block_ids.add_(page_base)
            ids.narrow(0, start, length).copy_(block_ids)
        first_slot = last_slot
    return ids
