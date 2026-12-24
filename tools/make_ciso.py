#!/usr/bin/env python3
"""
Pack a GameCube ISO into a compact CISO (compatible with gcn-recomp runtime/hw/di.cpp).
Optionally strips large .h4m movies and unused language folders (de/fr/es/it) while keeping
100% of disc headers, apploader, FST, main.dol, game assets, soundbank, and English files.
"""
import argparse
import struct
from pathlib import Path

BLOCK_SIZE = 0x10000  # 64 KiB -> 22,278 blocks for a 1.46 GB GC ISO (fits in 32,760 CISO map entries)


def parse_iso_ranges_to_keep(f, strip_movies: bool, strip_langs: set[str]):
    f.seek(0)
    hdr = f.read(0x440)
    dol_off, fst_off, fst_size = struct.unpack(">III", hdr[0x420:0x42C])

    # Keep boot header, bi2, apploader, FST, and main.dol
    f.seek(dol_off)
    dol_hdr = f.read(0x100)
    offs = struct.unpack(">18I", dol_hdr[0x00:0x48])
    sizes = struct.unpack(">18I", dol_hdr[0x90:0xD8])
    dol_end = dol_off + max(o + s for o, s in zip(offs, sizes) if s > 0)

    keep = [
        (0, 0x2440 + 0x20000),   # header + bi2 + apploader (generous)
        (fst_off, fst_off + fst_size),
        (dol_off, dol_end),
    ]

    f.seek(fst_off)
    fst = f.read(fst_size)
    num_entries = struct.unpack(">I", fst[8:12])[0]
    str_off = num_entries * 12

    def get_name(off):
        end = fst.find(b"\x00", str_off + off)
        return fst[str_off + off:end].decode("ascii", "replace")

    stack = [("", num_entries)]
    kept_files = 0
    stripped_files = 0
    for i in range(1, num_entries):
        while stack and i >= stack[-1][1]:
            stack.pop()
        fn, off, sz = struct.unpack(">III", fst[i * 12:(i + 1) * 12])
        name = get_name(fn & 0xFFFFFF)
        full = f"{stack[-1][0]}/{name}" if stack[-1][0] else name
        if fn >> 24:
            stack.append((full, sz))
            continue

        top = full.split("/")[0].lower()
        drop = False
        if strip_langs and top in strip_langs:
            drop = True
        if strip_movies and full.lower().endswith(".h4m") and full.lower() != "tpclogo.h4m":
            drop = True

        if drop:
            stripped_files += 1
        else:
            kept_files += 1
            if sz > 0:
                keep.append((off, off + sz))

    return keep, kept_files, stripped_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("iso", help="Source GameCube .iso")
    ap.add_argument("out", help="Output .ciso")
    ap.add_argument("--strip-movies", action="store_true", help="Drop large .h4m movies (keeps tpclogo.h4m)")
    ap.add_argument("--strip-langs", default="de,es,fr,it", help="Comma-separated top-level lang dirs to drop")
    args = ap.parse_args()

    src = Path(args.iso)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    iso_size = src.stat().st_size
    num_blocks = (iso_size + BLOCK_SIZE - 1) // BLOCK_SIZE
    assert num_blocks <= 0x8000 - 8, f"Too many blocks: {num_blocks}"

    strip_langs = {x.strip().lower() for x in args.strip_langs.split(",") if x.strip()}
    with open(src, "rb") as fin:
        keep_ranges, kept_n, dropped_n = parse_iso_ranges_to_keep(fin, args.strip_movies, strip_langs)
        used = bytearray(num_blocks)
        for start, end in keep_ranges:
            b0 = start // BLOCK_SIZE
            b1 = (end - 1) // BLOCK_SIZE
            for b in range(b0, min(b1 + 1, num_blocks)):
                used[b] = 1

        # Build 0x8000-byte CISO header
        hdr = bytearray(0x8000)
        hdr[0:4] = b"CISO"
        struct.pack_into("<I", hdr, 4, BLOCK_SIZE)

        stored_blocks = 0
        with open(dst, "wb") as fout:
            fout.write(hdr)  # placeholder
            for b in range(num_blocks):
                if not used[b]:
                    continue
                fin.seek(b * BLOCK_SIZE)
                chunk = fin.read(BLOCK_SIZE)
                if not any(chunk):
                    continue
                if len(chunk) < BLOCK_SIZE:
                    chunk = chunk + bytes(BLOCK_SIZE - len(chunk))
                hdr[8 + b] = 1
                fout.write(chunk)
                stored_blocks += 1
            fout.seek(0)
            fout.write(hdr)

    out_mb = dst.stat().st_size / (1024 * 1024)
    print(f"Wrote {dst} ({out_mb:.2f} MB) | kept {kept_n} files, stripped {dropped_n} | {stored_blocks}/{num_blocks} blocks stored")


if __name__ == "__main__":
    main()
