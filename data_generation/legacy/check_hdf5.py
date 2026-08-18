#!/usr/bin/env python3
"""
check_hdf5.py

A script to inspect the contents of HDF5 files, listing all keys and dataset information.

Usage:
    python check_hdf5.py --files file1.hdf5 file2.hdf5
    python check_hdf5.py --list list_of_files.txt

Author: OpenAI ChatGPT
Date: 2024-04-27
"""

import argparse
import h5py
import os
import sys

def print_hdf5_structure(name, obj):
    """
    Callback function for h5py's visititems to print the structure of the HDF5 file.

    Args:
        name (str): Name of the object within the HDF5 file.
        obj (h5py.Group or h5py.Dataset): The object itself.
    """
    indent_level = name.count('/')
    indent = '    ' * indent_level
    if isinstance(obj, h5py.Dataset):
        print(f"{indent}Dataset: {name}")
        print(f"{indent}    Shape: {obj.shape}")
        print(f"{indent}    Dtype: {obj.dtype}")
    elif isinstance(obj, h5py.Group):
        print(f"{indent}Group: {name}")

def inspect_hdf5_file(file_path):
    """
    Inspects a single HDF5 file and prints its structure.

    Args:
        file_path (str): Path to the HDF5 file.
    """
    if not os.path.isfile(file_path):
        print(f"Error: File '{file_path}' does not exist or is not a file.")
        return

    try:
        with h5py.File(file_path, 'r') as hdf5_file:
            print(f"\nInspecting HDF5 File: {file_path}")
            print("-" * (len(file_path) + 20))
            hdf5_file.visititems(print_hdf5_structure)
            print("-" * (len(file_path) + 20))
    except Exception as e:
        print(f"Failed to open '{file_path}': {e}")

def parse_arguments():
    """
    Parses command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Inspect the structure of HDF5 files.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    
    group.add_argument(
        '--files',
        metavar='FILE',
        type=str,
        nargs='+',
        help='Path(s) to HDF5 file(s) to inspect.'
    )
    
    group.add_argument(
        '-l', '--list',
        type=str,
        help='Path to a text file containing HDF5 file paths, one per line.'
    )
    
    return parser.parse_args()

def main():
    args = parse_arguments()

    hdf5_files = []

    if args.list:
        list_file = args.list
        if not os.path.isfile(list_file):
            print(f"Error: List file '{list_file}' does not exist or is not a file.")
            sys.exit(1)
        with open(list_file, 'r') as f:
            lines = f.readlines()
            hdf5_files = [line.strip() for line in lines if line.strip()]
    else:
        hdf5_files = args.files

    if not hdf5_files:
        print("No HDF5 files provided for inspection.")
        sys.exit(1)

    for file_path in hdf5_files:
        inspect_hdf5_file(file_path)

if __name__ == "__main__":
    main()
