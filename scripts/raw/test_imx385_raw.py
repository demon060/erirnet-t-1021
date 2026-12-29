#!/usr/bin/env python3
"""NumPy-only tests for IMX385 RAW12 GBRG packing and channel conversion."""
import tempfile
from pathlib import Path
import numpy as np
from basicsr.utils.imx385_raw import (
    read_raw12_u16, pack_gbrg, unpack_gbrg, normalize_packed_gbrg,
    gbrg_to_rggb_channels, rggb_to_gbrg_channels,
)

def main():
    raw = np.array([[101, 202, 101, 202],
                    [303, 404, 303, 404],
                    [101, 202, 101, 202],
                    [303, 404, 303, 404]], dtype=np.uint16)
    packed = pack_gbrg(raw)
    assert packed.shape == (4, 2, 2)
    assert [int(packed[i, 0, 0]) for i in range(4)] == [101, 202, 303, 404]
    assert np.array_equal(unpack_gbrg(packed), raw)
    model_order = gbrg_to_rggb_channels(packed)
    assert [int(model_order[i, 0, 0]) for i in range(4)] == [303, 101, 404, 202]
    assert np.array_equal(rggb_to_gbrg_channels(model_order), packed)
    words = np.array([0, 240, 2048, 4095], dtype=np.uint16)
    with tempfile.TemporaryDirectory() as td:
        lsb, msb = Path(td)/"lsb.bin", Path(td)/"msb.bin"
        words.astype("<u2").tofile(lsb)
        (words << 4).astype("<u2").tofile(msb)
        a = read_raw12_u16(lsb, 2, 2, "lsb")
        b = read_raw12_u16(msb, 2, 2, "msb")
        assert np.array_equal(a, b)
        assert np.array_equal(a.reshape(-1), words)
    p = np.array([[[250]], [[260]], [[270]], [[280]]], dtype=np.uint16)
    n = normalize_packed_gbrg(p, [240, 250, 260, 270], 4095)
    expected = np.array([10, 10, 10, 10]) / np.array([3855, 3845, 3835, 3825])
    assert np.allclose(n[:, 0, 0], expected)
    print("IMX385 GBRG RAW tests: PASS")

if __name__ == "__main__":
    main()
