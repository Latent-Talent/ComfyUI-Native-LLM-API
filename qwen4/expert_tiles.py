"""Byte-only staging layout. Scales, channel factors and LUT stay canonical."""
TILED_FORMAT = "qwen4-comfy-w3a8-v3-tiles"
LAYOUT = "n16_k256_split_v1"


def row_windows(n, validation=False):
    """Sample both halves of fused gate/up and spread rows across down projections."""
    if n < 64:
        raise ValueError("Need at least 64 expert rows")
    return [(i*n//8 + ((i+1)*n//8 - i*n//8 - 8 if validation else 0), 8)
            for i in range(8)]


def tile_shape(count, n, k, bits):
    if bits not in (3, 4) or min(count, n, k) <= 0 or n % 16 or k % 256:
        raise ValueError("Expected N16 K256 aligned W3/W4 experts")
    return [count, n//16, k//256, 16, bits*32]


def pack_rows(rows, bits):
    import numpy as np
    n, width = rows.shape
    k = width*8//bits
    shape = tile_shape(1, n, k, bits)[1:]
    if rows.dtype.itemsize != 1 or width != k*bits//8:
        raise ValueError("Expected packed byte rows")
    tiles = np.empty(shape, dtype=rows.dtype)
    # Kitchen W3 stores the entire low two-bit plane before the high one.
    for start, end in ([(0,64),(64,96)] if bits == 3 else [(0,128)]):
        plane = rows[:, start*shape[1]:end*shape[1]]
        tiles[..., start:end] = plane.reshape(n//16,16,k//256,end-start).swapaxes(1,2)
    return tiles


def unpack_bank(tiles, bits):
    import numpy as np
    e, blocks, groups, _, _ = tiles.shape
    n, k = blocks*16, groups*256
    if list(tiles.shape) != tile_shape(e,n,k,bits) or tiles.dtype.itemsize != 1:
        raise ValueError("Invalid tiled expert bank")
    rows = np.empty((e,n,k*bits//8), dtype=tiles.dtype)
    for start, end in ([(0,64),(64,96)] if bits == 3 else [(0,128)]):
        region = rows[:,:,start*groups:end*groups]
        region.reshape(e,blocks,16,groups,end-start)[:] = tiles[...,start:end].swapaxes(2,3)
    return rows


def checked_tile(tensor, bits):
    import numpy as np
    import torch
    rows = tensor.detach().cpu().numpy()
    tiles = pack_rows(rows, bits)
    if not np.array_equal(unpack_bank(tiles[None], bits)[0], rows):
        raise ValueError("Expert tiling changed packed codes")
    return torch.from_numpy(tiles)
