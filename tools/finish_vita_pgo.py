"""Restore GCC's hosted run summary from freestanding arc-only snapshots."""
import argparse
import json
from pathlib import Path
from struct import iter_unpack, pack, unpack_from


GCC_15_2 = b'*25B'
ARC_COUNTERS = 0x01a10000
OBJECT_SUMMARY = 0xa1000000


def read_stream(path, profile_dir):
    blob = path.read_bytes()
    offset, largest = 0, 0
    names = set()
    while offset < len(blob):
        if blob[offset:offset + 8] != b'nfcg' + GCC_15_2:
            raise ValueError(f'Invalid GCC 15.2 filename record at {offset} in {path}')
        size, = unpack_from('<I', blob, offset + 8)
        start = offset + 12
        offset = start + size
        name = Path(blob[start:offset - 1].decode())
        if not size or blob[offset - 1] != 0 or name.parent != profile_dir or name.name in names:
            raise ValueError(f'Invalid or duplicate compiler object in {path}')
        names.add(name.name)
        if blob[offset:offset + 8] != b'adcg' + GCC_15_2:
            raise ValueError(f'Invalid GCC 15.2 object record in {path}')
        offset += 16  # Magic, version, stamp, checksum.
        while True:
            tag, = unpack_from('<I', blob, offset)
            offset += 4
            if not tag:
                break
            length, = unpack_from('<i', blob, offset)
            offset += 4
            if length > len(blob) - offset:
                raise ValueError(f'Truncated GCC record in {path}')
            if tag == ARC_COUNTERS and length > 0:
                largest = max(largest, max(value for value, in
                    iter_unpack('<Q', blob[offset:offset + length])))
            offset += max(length, 0)  # Negative lengths encode zero-filled counters.
    if not largest:
        raise ValueError(f'No executed arc counters in {path}')
    return names, largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile_dir', type=Path)
    parser.add_argument('streams', type=Path, nargs='+')
    args = parser.parse_args()
    directory = args.profile_dir.resolve()
    streams = [path.resolve() for path in args.streams]
    if len(set(streams)) != len(streams):
        raise ValueError('Provide each process snapshot once')
    measured = [read_stream(path, directory) for path in streams]
    names = {path.name for path in directory.glob('*.gcda')}
    if not names or any(names != run_names for run_names, _ in measured):
        raise ValueError('Merged objects differ from the Vita snapshots')

    # libgcov's hosted writer adds each run's global maximum arc count
    # to sum_max. The freestanding serializer omits the summary entirely.
    summary = pack('<IIII', OBJECT_SUMMARY, 8, len(streams), sum(value for _, value in measured))
    updated = []
    for name in sorted(names):
        path = directory / name
        blob = path.read_bytes()
        if blob[:8] != b'adcg' + GCC_15_2 or unpack_from('<II', blob, 16) != (OBJECT_SUMMARY, 8):
            raise ValueError(f'Unexpected merged object summary in {name}')
        if blob[16:32] not in (summary, pack('<IIII', OBJECT_SUMMARY, 8, 0, 0)):
            raise ValueError(f'Conflicting run summary in {name}')
        updated.append((path, blob[:16] + summary + blob[32:]))
    for path, blob in updated:
        partial = path.with_suffix('.partial')
        partial.write_bytes(blob)
        partial.replace(path)
    report = {
        'objects': len(names), 'runs': len(streams),
        'run_max': {path.name: value for path, (_, value) in zip(streams, measured)},
        'sum_max': sum(value for _, value in measured),
    }
    (directory / 'pokechan-training-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
