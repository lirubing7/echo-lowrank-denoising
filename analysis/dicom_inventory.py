"""Header-only survey of a DICOM folder (recursive) -> CSV with a category per file.

    python analysis/dicom_inventory.py --data "<dicom folder>" --out results/dicom_inventory.csv

Categories: philips3d (has private tag (3001,1001) = number of slices -> 3D+t volume),
cine2d (multi-frame 2D), still (single frame), phantom (file name cube/cylinder/heartModel),
other (not an image DICOM / unreadable). `meta_repaired` = 1 when the file-meta group
had been zeroed by anonymisation and the dataset was read from after it.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import os
from collections import Counter

import lowrank as lr

FIELDS = ["Manufacturer", "Modality", "SOPClassUID", "Rows", "Columns", "NumberOfFrames",
          "FrameTime", "PhotometricInterpretation", "SamplesPerPixel", "BitsAllocated"]


def inventory(root):
    rows = []
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            err, d, rep = "", None, False
            try:
                d, rep = lr.read_dicom(p, stop_before_pixels=True)
            except Exception as e:  # noqa: BLE001
                err = str(e)[:120]
            r = dict(path=os.path.relpath(p, root), size_mb=round(os.path.getsize(p) / 2 ** 20, 2))
            for f in FIELDS:
                r[f] = str(getattr(d, f, "")) if d is not None else ""
            r["private_3001_1001"] = str(d[0x3001, 0x1001].value) if d is not None and (0x3001, 0x1001) in d else ""
            fm = getattr(d, "file_meta", None) if d is not None else None
            ts = str(getattr(fm, "TransferSyntaxUID", "") or "") if fm is not None else ""
            if rep or not ts.strip("\x00 "):
                ts = "(zeroed; read as explicit VR LE)" if rep else ts
            r["TransferSyntaxUID"] = ts
            r["category"] = lr.dicom_category(p, d)
            r["meta_repaired"] = int(rep)
            r["error"] = err
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/dicom_inventory.csv")
    a = ap.parse_args()
    rows = inventory(a.data)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(Counter(r["category"] for r in rows))
    print("meta repaired:", sum(r["meta_repaired"] for r in rows))
    print("wrote", a.out, len(rows), "files")


if __name__ == "__main__":
    main()
