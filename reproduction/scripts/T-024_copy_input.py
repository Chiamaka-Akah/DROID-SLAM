"""T-024 step 1: copy the first 300 png files (sorted by name) of the T-022 cam1 folder, byte for byte, to
results/T-024/input/cam1_first300/. The source folder is only read."""
import hashlib
import shutil
from pathlib import Path

SRC = Path(r"D:\Robotics\Droid-SLAM-deprated\data\derived\nufr_m3f\isec_1st_floor_s0\cam1")
DST = Path(r"D:\Robotics\DroidSLAM\results\T-024\input\cam1_first300")
N = 300


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


names = sorted(p.name for p in SRC.iterdir())[:N]
DST.mkdir(parents=True, exist_ok=True)
assert not any(DST.iterdir()), "destination not empty"
for n in names:
    shutil.copyfile(SRC / n, DST / n)
bad = [n for n in names if sha(SRC / n) != sha(DST / n)]
tot = sum((DST / n).stat().st_size for n in names)
print(f"copied {len(names)} files, {tot / 2**20:.1f} MiB, first={names[0]} last={names[-1]}, mismatches={len(bad)}")
