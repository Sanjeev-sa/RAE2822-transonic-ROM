"""Minimal reader for SU2 surface_flow.vtu (raw appended, UInt64 header)."""
import re
import numpy as np


def read_vtu(path):
    raw = open(path, 'rb').read()
    start = raw.index(b'<AppendedData')
    start = raw.index(b'_', start) + 1
    head = raw[:start].decode('latin1')
    out = {}
    for m in re.finditer(r'<DataArray type="(\w+)" Name="([^"]*)" NumberOfComponents= "(\d+)" offset="(\d+)"', head):
        typ, name, nc, off = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        n = int(np.frombuffer(raw, np.uint64, 1, start + off)[0])
        dt = {'Float32': np.float32, 'Int32': np.int32, 'UInt8': np.uint8}[typ]
        a = np.frombuffer(raw, dt, n // np.dtype(dt).itemsize, start + off + 8)
        out[name or 'Points'] = a.reshape(-1, nc) if nc > 1 else a
    return out
