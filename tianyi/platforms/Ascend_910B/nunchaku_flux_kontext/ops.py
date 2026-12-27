"""Match the BF16 products and FP32 accumulation of the Kontext AWQ kernel."""

from tianyi.platforms.Ascend_910B.nunchaku_031_flux1_dev import ops

Projection = ops.Projection


class Modulation(ops.Modulation):
    def __init__(self, state, name, device):
        super().__init__(state, name, device)
        self.weight = self.weight.view(-1, 96, 32).permute(2, 1, 0).contiguous()

    def __call__(self, embedding):
        # Each lane reads 32 columns. The first 32 lanes take a second tile.
        products = self.weight * embedding.view(96, 32).T.contiguous().unsqueeze(-1)
        sums = products[0, :64].float()
        for row in products[1:].unbind():
            sums.add_(row[:64].float())
        for row in products.unbind():
            sums[:32].add_(row[64:].float())

        # Reduce eight lanes per warp, then add the eight warps in order.
        lanes = sums.view(8, 8, -1)
        for width in (4, 2, 1):
            lanes = lanes[:, :width] + lanes[:, width:]
        result = lanes[0].clone()
        for warp in lanes[1:].unbind():
            result.add_(warp)
        return result.bfloat16() + self.bias
