import unittest
import numpy as np
from qwen4.expert_tiles import LAYOUT, pack_rows, unpack_bank, row_windows
from qwen4.convert_w3a8 import validate_bank, grouped_config
from qwen4.converter_node import Qwen4W3A8Converter


class ExpertTiles(unittest.TestCase):
    def test_byte_identity(self):
        rng = np.random.default_rng(126)
        for bits in (3, 4):
            for n,k in ((64,256), (512,2048), (2048,512), (1024,2048)):
                rows = rng.integers(0,256,(2,n,k*bits//8),dtype=np.uint8)
                tiled = np.stack([pack_rows(r,bits) for r in rows])
                self.assertEqual(tiled.nbytes,rows.nbytes)
                self.assertEqual(tiled.shape,(2,n//16,k//256,16,bits*32))
                np.testing.assert_array_equal(rows, unpack_bank(tiled,bits))

    def test_planes(self):
        rows = np.arange(32*384,dtype=np.uint32).reshape(32,384).astype(np.uint8)
        tiles = pack_rows(rows,3)
        for i in range(32):
            for j in range(4):
                tile = tiles[i//16,j,i%16]
                self.assertEqual(tile[:64].tolist(),rows[i,j*64:j*64+64].tolist())
                self.assertEqual(tile[64:].tolist(),rows[i,256+j*32:288+j*32].tolist())

    def test_bad_shapes(self):
        for shape in ((17,96),(16,97),(16,48)):
            with self.assertRaises(ValueError):
                pack_rows(np.empty(shape,dtype=np.uint8),3)

    def test_balanced(self):
        for n in (64,128,512,2048):
            for test in (False,True):
                rows = [i for lo,count in row_windows(n,test) for i in range(lo,lo+count)]
                self.assertEqual(len(set(rows)),64)
                self.assertEqual(sum(i<n//2 for i in rows),32)
                self.assertLess(max(rows),n)

    def test_manifest(self):
        header = {"packed":dict(shape=[1,4,2,16,96],dtype="U8"),
                  "weight_s_rel":dict(shape=[1,64,32],dtype="F8_E4M3"),
                  "weight_s_channel":dict(shape=[1,64]),
                  "weight_codebook":dict(shape=[8])}
        group = dict(precision="w3a8",expert_indices=[0],config=dict(grouped_config(3),num_experts=1),
                     packed_layout=LAYOUT,tensors={k:k for k in header})
        record = dict(original_shape=[1,64,512],groups=[group])
        validate_bank(record,header)
        group["config"]["convrot_groupsize"]=128
        with self.assertRaises(ValueError):
            validate_bank(record,header)

    def test_default_compatible(self):
        self.assertFalse(Qwen4W3A8Converter.INPUT_TYPES()["optional"]["strata_tiles"][1]["default"])
