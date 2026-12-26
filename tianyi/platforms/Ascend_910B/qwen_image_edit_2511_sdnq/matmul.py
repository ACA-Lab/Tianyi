def scaled_int8_matmul(x, weight, input_scale, weight_scale):
    # 1024 products of signed bytes fit exactly in the FP32 significand.
    total = None
    for left, right in zip(x.split(1024, 1), weight.split(1024, 0), strict=True):
        block = (left.float() @ right.float()).int()
        total = block if total is None else total + block
    return total.float() * input_scale.float() * weight_scale.float()
