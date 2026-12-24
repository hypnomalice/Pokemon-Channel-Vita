#!/usr/bin/env python3
import sys
import struct
from pathlib import Path

fst_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path(__file__).resolve().parent.parent / "work" / "fst.bin")
b = fst_path.read_bytes()
n = struct.unpack(">I", b[8:12])[0]
st = n * 12
stk = [("", n)]
for i in range(1, n):
    while stk and i >= stk[-1][1]:
        stk.pop()
    fn, off, sz = struct.unpack(">III", b[i * 12:i * 12 + 12])
    nm = b[st + (fn & 0xFFFFFF):b.find(0, st + (fn & 0xFFFFFF))].decode("ascii", "replace")
    full = (stk[-1][0] + "/" + nm) if stk[-1][0] else nm
    if fn >> 24:
        stk.append((full, sz))
    elif full.lower().endswith((".h4m", ".g4m")):
        print(f"{sz / 1048576:7.2f} MB  {full}")
