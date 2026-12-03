"""Minimal pure-PyTorch stand-in for torch_scatter (no Windows cu130 wheel exists).

DROID-SLAM only calls scatter_sum / scatter_mean with a 1-D index along one dim
(droid_slam/droid_net.py, droid_slam/geom/ba.py). index_add_ gives the same result.
"""
import torch

__version__ = "0.0.shim"


def _prep(src, index, dim, dim_size):
    dim = dim % src.dim()
    if index.dim() != 1:
        raise NotImplementedError("torch_scatter shim: only 1-D index is supported")
    index = index.to(device=src.device, dtype=torch.long)
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    return dim, index, shape


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    dim, index, shape = _prep(src, index, dim, dim_size)
    if out is None:
        out = torch.zeros(shape, dtype=src.dtype, device=src.device)
    return out.index_add_(dim, index, src)


scatter_add = scatter_sum


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    dim, index, shape = _prep(src, index, dim, dim_size)
    total = scatter_sum(src, index, dim, out, shape[dim])
    count = torch.zeros(shape[dim], dtype=src.dtype, device=src.device)
    count.index_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    count = count.clamp(min=1)
    view = [1] * src.dim()
    view[dim] = shape[dim]
    if total.is_floating_point():
        return total / count.view(view)
    return total.div_(count.view(view), rounding_mode="floor")
