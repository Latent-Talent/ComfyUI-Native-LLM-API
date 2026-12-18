import unittest
import numpy as np
from qwen4.expert_tiles import pack_rows
from qwen4.tile_benchmark import select_banks


class TestTileBenchmark(unittest.TestCase):
    def test_projection_addresses(self):
        rng = np.random.default_rng(5)
        for bits in (3,4):
            for n,k in ((64,256),(512,2048),(2048,512)):
                rows = rng.integers(0,256,(3,n,k*bits//8),dtype=np.uint8)
                tiles = np.stack([pack_rows(x,bits) for x in rows]).ravel()
                r = np.array([0,1,15,16,n-1,n,n+16,3*n-1])[:,None]
                c = np.arange(k//4)[None,:]
                base = ((r//16*(k//256) + c//64)*16 + r%16)*bits*32
                col = c%64
                ref = rows.reshape(3*n,-1)
                if bits == 3:
                    np.testing.assert_array_equal(tiles[base+col],ref[r,c])
                    np.testing.assert_array_equal(tiles[base+64+col//2],ref[r,k//4+c//2])
                else:
                    for offset in (0,1):
                        np.testing.assert_array_equal(tiles[base+2*col+offset],ref[r,2*c+offset])

    def test_mixed(self):
        def group(count,bits):
            return dict(precision=f"w{bits}a8", expert_indices=list(range(count)))
        a = dict(groups=[group(2,4),group(8,3)])
        b = dict(groups=[group(32,3),group(16,4)])
        selected = select_banks(dict(expert_banks={"a.gate_up_proj":a,"b.gate_up_proj":b,"down_proj":a}))
        self.assertEqual(sorted((x[4],x[5],x[0]) for x in selected),
                         [(3,False,8),(3,True,32),(4,True,16)])
        with self.assertRaises(ValueError):
            select_banks(dict(expert_banks={"down_proj":a}))
