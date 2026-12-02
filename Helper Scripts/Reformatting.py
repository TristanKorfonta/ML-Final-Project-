#!/usr/bin/env python3
# python3 Reformatting.py Cam_Cpeed.txt Cam_Speed_1.csv 

import argparse
import os
import sys
from decimal import Decimal, InvalidOperation

HEADER = ["t_us", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps", "roll_deg", "pitch_deg"]


def parse_line(line):
    """Return (epoch_seconds, [8 values]) or None if the line isn't data."""
    parts = line.strip().split(",", 2)
    if len(parts) != 3:
        return None
    try:
        t = Decimal(parts[1].strip())
    except InvalidOperation:
        return None
    vals = [v.strip() for v in parts[2].split("|")]
    if len(vals) != 8:
        return None
    try:
        for v in vals:
            float(v)
    except ValueError:
        return None
    return t, vals


def main():
    ap = argparse.ArgumentParser(description="Reformat an IMU log into a CSV file.")
    ap.add_argument("input", help="input .txt file")
    ap.add_argument("output", nargs="?", help="output .csv file (default: <input>_fixed.csv)")
    ap.add_argument("--absolute", action="store_true",
                    help="use full epoch time in microseconds instead of starting at 0")
    args = ap.parse_args()

    out_path = args.output or os.path.splitext(args.input)[0] + "_fixed.csv"
    if os.path.abspath(out_path) == os.path.abspath(args.input):
        sys.exit("Output file must be different from the input file.")

    t0 = None
    written = 0
    skipped = []

    with open(args.input, encoding="utf-8", errors="replace") as fin, \
         open(out_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write(",".join(HEADER) + "\n")
        for lineno, line in enumerate(fin, 1):
            if not line.strip():
                continue
            parsed = parse_line(line)
            if parsed is None:
                skipped.append((lineno, line.strip()))
                continue
            t, vals = parsed
            if t0 is None:
                t0 = Decimal(0) if args.absolute else t
            t_us = int((t - t0) * 1_000_000)
            fout.write(",".join([str(t_us)] + vals) + "\n")
            written += 1

    print(f"Wrote {written} rows to {out_path}")
    if skipped:
        print(f"Skipped {len(skipped)} non-data line(s):")
        for n, text in skipped[:10]:
            print(f"  line {n}: {text[:80]}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")


if __name__ == "__main__":
    main()