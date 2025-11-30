#!/usr/bin/env python3
"""
normalize_by_width.py

Read a CSV with columns: x, y, A, r
Compute width = sqrt(A * r)
Normalize x, y, and A by width
Leave r unchanged
Save to a new CSV file.
"""

import argparse
import pandas as pd
import numpy as np
import os


def normalize_csv(input_path: str, output_path: str):
    # 1) Read the CSV
    df = pd.read_csv(input_path)

    # 2) Compute width = sqrt(A * r)
    df['width'] = np.sqrt(df['A'] * df['r'])

    # 3) Normalize x, y, A by width
    df['x_norm'] = df['x'] / df['width']
    df['y_norm'] = df['y'] / df['width']
    df['A_norm'] = df['A'] / (df['width'] ** 2)

    # 4) Save to new CSV
    #    Only attempt to make directories if a directory was specified
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)  # create parent dirs if needed
    df.to_csv(output_path, index=False)
    print(f"Saved normalized data to {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Normalize x, y, A by sqrt(A*r) and save to new CSV."
    )
    parser.add_argument(
        "input_csv",
        help="Path to input CSV file (must contain columns x,y,A,r)"
    )
    parser.add_argument(
        "-o", "--output_csv",
        help="Path for output CSV (default: input_norm.csv)",
        default=None
    )

    args = parser.parse_args()
    inp = args.input_csv
    out = args.output_csv or inp.rsplit('.',1)[0] + "_norm.csv"
    normalize_csv(inp, out)

if __name__ == "__main__":
    main()