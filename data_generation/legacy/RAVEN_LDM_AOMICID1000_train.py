import os
import time
import csv
import h5py
import numpy as np
import argparse
import matplotlib.pyplot as plt
import pandas as pd
import nibabel as nib 
from nibabel import processing as nibp

# ------------------------------------------------------------------------
# 1) Locally define extract_bbox
# ------------------------------------------------------------------------
def extract_bbox(mask: np.ndarray):
    """
    Given a 3D mask (uint8) of shape (Dx, Dy, Dz) with 1 = foreground, 0 = background,
    returns the bounding box indices (x_min, x_max, y_min, y_max, z_min, z_max)
    that encapsulate all non-zero voxels. If mask is empty (no foreground),
    it returns the entire volume shape (i.e., no cropping).
    """
    coords = np.argwhere(mask > 0)
    if coords.shape[0] == 0:
        # No foreground present; return the entire volume
        Dx, Dy, Dz = mask.shape
        return 0, Dx, 0, Dy, 0, Dz

    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0) + 1  # +1 to make the end index exclusive
    return x_min, x_max, y_min, y_max, z_min, z_max


# ------------------------------------------------------------------------
# 2) extract_3d_patches function
# ------------------------------------------------------------------------
def extract_3d_patches(
    volume: np.ndarray,
    mask: np.ndarray,
    patch_size=(64, 64, 64),
    stride=(32, 32, 32),
    foreground_threshold=0.4
) -> np.ndarray:
    """
    Given a 3D volume of shape (Dx, Dy, Dz) and a corresponding mask of the same shape,
    zero-pad them symmetrically so that (volume_dim + padding - patch_size) is divisible
    by stride in each dimension. Then extract 3D patches of shape patch_size using
    a sliding-window approach with the given stride, keeping only those patches
    where the fraction of foreground voxels in the mask is > foreground_threshold.

    Args:
        volume (numpy.ndarray): 3D volume of shape (Dx, Dy, Dz).
        mask (numpy.ndarray): 3D mask of the same shape (Dx, Dy, Dz), dtype=uint8,
                              with 1 = foreground, 0 = background.
        patch_size (tuple): 3D size of each patch (px, py, pz).
        stride (tuple): 3D stride for the sliding window (sx, sy, sz).
        foreground_threshold (float): A patch is kept if
            (number_of_foreground_voxels / total_voxels_in_patch) > foreground_threshold.

    Returns:
        patches (numpy.ndarray): 4D array of shape (N, px, py, pz), where N is the
                                 number of extracted patches whose mask coverage
                                 is above the threshold.
    """
    px, py, pz = patch_size
    sx, sy, sz = stride

    Dx, Dy, Dz = volume.shape
    # Sanity check: volume and mask must have same shape
    if mask.shape != volume.shape:
        raise ValueError("Volume and mask must have the same shape.")

    # --------------------------------------
    # 1) Compute symmetrical padding for X
    # --------------------------------------
    leftover_x = (Dx - px) % sx
    needed_x = 0
    if Dx < px:
        needed_x = (px - Dx)
    if leftover_x != 0:
        needed_x = max(needed_x, sx - leftover_x)
    pad_x_left = needed_x // 2
    pad_x_right = needed_x - pad_x_left

    # --------------------------------------
    # 2) Compute symmetrical padding for Y
    # --------------------------------------
    leftover_y = (Dy - py) % sy
    needed_y = 0
    if Dy < py:
        needed_y = (py - Dy)
    if leftover_y != 0:
        needed_y = max(needed_y, sy - leftover_y)
    pad_y_left = needed_y // 2
    pad_y_right = needed_y - pad_y_left

    # --------------------------------------
    # 3) Compute symmetrical padding for Z
    # --------------------------------------
    leftover_z = (Dz - pz) % sz
    needed_z = 0
    if Dz < pz:
        needed_z = (pz - Dz)
    if leftover_z != 0:
        needed_z = max(needed_z, sz - leftover_z)
    pad_z_left = needed_z // 2
    pad_z_right = needed_z - pad_z_left

    # --------------------------------------
    # 4) Pad the volume and mask symmetrically
    # --------------------------------------
    volume_padded = np.pad(
        volume,
        pad_width=((pad_x_left, pad_x_right),
                   (pad_y_left, pad_y_right),
                   (pad_z_left, pad_z_right)),
        mode='constant',
        constant_values=0
    )
    mask_padded = np.pad(
        mask,
        pad_width=((pad_x_left, pad_x_right),
                   (pad_y_left, pad_y_right),
                   (pad_z_left, pad_z_right)),
        mode='constant',
        constant_values=0  # 0 is background
    )

    Nx, Ny, Nz = volume_padded.shape

    kept_patches = []
    # --------------------------------------
    # 5) Sliding window & foreground filter
    # --------------------------------------
    for x in range(0, Nx - px + 1, sx):
        for y in range(0, Ny - py + 1, sy):
            for z in range(0, Nz - pz + 1, sz):
                patch_vol = volume_padded[x:x+px, y:y+py, z:z+pz]
                patch_mask = mask_padded[x:x+px, y:y+py, z:z+pz]

                # Fraction of foreground in this patch
                frac_fg = patch_mask.sum() / patch_mask.size

                # Keep the patch if fraction of foreground > threshold
                if frac_fg > foreground_threshold:
                    kept_patches.append(patch_vol)

    if len(kept_patches) == 0:
        return np.empty((0, px, py, pz), dtype=volume.dtype)

    return np.stack(kept_patches, axis=0)


# ------------------------------------------------------------------------
# 3) Utility functions for CSV splitting, etc.
# ------------------------------------------------------------------------
def get_splits(csv_file, total_splits):
    """
    Minimal placeholder: returns array of indices for partitioning the CSV rows
    into 'total_splits' splits.
    E.g. if CSV has 100 entries and total_splits=5, returns [0, 20, 40, 60, 80, 100].
    """
    with open(csv_file, 'r') as f:
        row_count = sum(1 for _ in f)
    chunk_size = row_count // total_splits
    splits = [i * chunk_size for i in range(total_splits)]
    splits.append(row_count)
    return splits


def is_idx_within_split(idx, current_split, split_indices, total_splits):
    """
    Checks if the CSV row index 'idx' is in the range for the current split.
    """
    start_idx = split_indices[current_split]
    end_idx = split_indices[current_split + 1]
    return (start_idx <= idx < end_idx)


def get_new_fname(base_name, current_split, total_splits):
    """
    If total_splits > 1, name files as base_name_0.hdf5, base_name_1.hdf5, etc.
    Otherwise, just return base_name.
    """
    if total_splits > 1:
        name, ext = os.path.splitext(base_name)
        return f"{name}_{current_split}.hdf5"
    else:
        return base_name


# ------------------------------------------------------------------------
# 4) A minimal placeholder for load_image_masked
#    (Replace with your actual loading & thresholding code)
# ------------------------------------------------------------------------
def load_image_masked(img_filename, im_threshold = 15):
    orig = nib.load(img_filename)
    shape = orig.shape
    zoom = orig.header.get_zooms()
    print("Reshaping to standard RAS orientation....")
    orig = nibp.conform(orig, out_shape=shape, voxel_size=zoom, order=3, cval=0.0, orientation='RAS', out_class=None)
    if len(zoom) == 4:
        zoom = zoom[:-1]
    orig_data = orig.get_fdata()
    orig_data = orig_data.astype(np.uint8)
    mask = orig_data > im_threshold
    mask = mask.astype(np.uint8)
    orig_data = orig_data

    return zoom, orig_data, mask


# ------------------------------------------------------------------------
# 5) Main Class: PopulationDataset
# ------------------------------------------------------------------------
class PopulationDataset:
    """
    Class to load all images from a CSV file and store 3D patches in an HDF5 file.
    Each entry in the dataset is a 3D patch. We have modified this class to crop
    the volume + mask to the bounding box before patch extraction.
    """

    def __init__(self, params):
        self.csv_file = params["csv_file"]
        self.dataset_name = params["dataset_name"]
        self.dataset_path = params["dataset_path"]
        self.im_threshold = params["im_threshold"]
        self.total_splits = params["total_splits"]

    def create_hdf5_dataset(self, patch_size=(64, 64, 64), stride=(32, 32, 32)):
        """
        Creates HDF5 dataset(s) of 3D patches by:
          1) Loading each volume & mask from a CSV file
          2) Cropping them to the bounding box to remove extra background
          3) Symmetrically padding the volume as needed
          4) Extracting 3D patches
          5) Saving them to an HDF5 file
        """
        start_d = time.time()

        if not os.path.exists(self.dataset_path):
            os.mkdir(self.dataset_path)
            print("Created folder " + self.dataset_path)

        # Get the split indices if you have large CSV lists
        split_indices = get_splits(self.csv_file, self.total_splits)

        for current_split in range(self.total_splits):
            # Prepare placeholders for data accumulation
            all_patches = np.empty((0, *patch_size), dtype=np.uint8)
            all_zooms_x = []
            all_zooms_y = []
            all_zooms_z = []
            subjects = []

            with open(self.csv_file, mode='r') as file:
                csv_reader = csv.reader(file)
                idx = 0
                print(
                    f'Processing split {current_split + 1} of {self.total_splits} '
                    f'[{split_indices[current_split]} to {split_indices[current_split + 1] - 1}] ...'
                )

                for row in csv_reader:
                    if is_idx_within_split(idx, current_split, split_indices, self.total_splits):
                        current_subject_fpath = row[0]
                        try:
                            start = time.time()
                            print(f"Volume #{idx+1} | Loading {current_subject_fpath}...")

                            # load_image_masked returns (zoom, volume, mask)
                            zoom, volume, mask = load_image_masked(
                                current_subject_fpath,
                                im_threshold=self.im_threshold
                            )

                            # ---------------------------------------------------------
                            # Crop the volume and mask to the bounding box
                            # ---------------------------------------------------------
                            x_min, x_max, y_min, y_max, z_min, z_max = extract_bbox(mask)
                            volume = volume[x_min:x_max, y_min:y_max, z_min:z_max]
                            mask = mask[x_min:x_max, y_min:y_max, z_min:z_max]

                            # ---------------------------------------------------------
                            # 3D patch extraction with symmetrical zero-padding
                            # ---------------------------------------------------------
                            patches = extract_3d_patches(
                                volume,
                                mask,
                                patch_size=patch_size,
                                stride=stride,
                                foreground_threshold=0.4
                            )

                            # Accumulate results:
                            if patches.shape[0] > 0:
                                # Add newly extracted patches
                                all_patches = np.concatenate([all_patches, patches], axis=0)

                                # For each patch in the volume, the zoom remains the same
                                n_patches = patches.shape[0]
                                all_zooms_x += [zoom[0]] * n_patches
                                all_zooms_y += [zoom[1]] * n_patches
                                all_zooms_z += [zoom[2]] * n_patches

                                # Store subject name as ASCII
                                sub_name = os.path.basename(current_subject_fpath)
                                subjects += [sub_name.encode("ascii", "ignore")] * n_patches

                            end = time.time() - start
                            print(f" -> Extracted {patches.shape[0]} patches in {end:.3f}s")

                        except Exception as e:
                            print(f"Volume #{idx+1} -> Failed Reading Data. Error: {e}")
                            pass

                    idx += 1  # Move to the next CSV entry

            # Write out the final dataset for this split
            current_hdf5_fname = os.path.join(self.dataset_path, self.dataset_name)
            current_hdf5_fname = get_new_fname(
                current_hdf5_fname,
                current_split,
                self.total_splits
            )
            print(f'Saving dataset into: {current_hdf5_fname} ...')

            with h5py.File(current_hdf5_fname, "w") as hf:
                hf.create_dataset('orig_dataset_imgs', data=all_patches, compression='gzip')
                hf.create_dataset("orig_zooms_x", data=np.array(all_zooms_x), compression='gzip')
                hf.create_dataset("orig_zooms_y", data=np.array(all_zooms_y), compression='gzip')
                hf.create_dataset("orig_zooms_z", data=np.array(all_zooms_z), compression='gzip')
                dt = h5py.special_dtype(vlen=str)
                hf.create_dataset("subject", data=subjects, dtype=dt, compression="gzip")

            end_d = time.time() - start_d
            print(f"Successfully written {current_hdf5_fname} in {end_d:.3f} seconds.")


# ------------------------------------------------------------------------
# 6) Command-line / main entry
# ------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='HDF5 Creation for 3D Patches with Symmetric Padding & Bounding Box')
    parser.add_argument('--hdf5_name', type=str, default="AOMICID1000_train_patches.hdf5",
                        help='Name of output HDF5 dataset.')
    parser.add_argument('--hdf5_path', type=str,
                        default="/data/dadmah/gonwal2/Documents/SuperResolution/datasets/RAVEN_LDM_3D/train/",
                        help='Folder to save the HDF5 dataset.')
    parser.add_argument('--csv_file_images', type=str,
                        default="/data/dadmah/gonwal2/Documents/datasets/Datasets_raw/ALL_pp1_datasplit_csvs/AOMICID1000_train.csv",
                        help="CSV file listing subjects to include.")
    parser.add_argument('--patch_size', nargs=3, type=int, default=[96, 96, 96],
                        help="Size of the 3D patch: [px, py, pz].")
    parser.add_argument('--stride', nargs=3, type=int, default=[96, 96, 96],
                        help="Stride of the sliding window: [sx, sy, sz].")
    parser.add_argument('--intensity_threshold', type=float, default=15,
                        help="Minimum intensity threshold for masking the brain images.")
    parser.add_argument('--total_splits', type=int, default=1,
                        help="Number of HDF5 files to split into (for memory constraints).")

    args = parser.parse_args()
    info = {
        "dataset_name": args.hdf5_name,
        "dataset_path": args.hdf5_path,
        "csv_file": args.csv_file_images,
        "im_threshold": args.intensity_threshold,
        "total_splits": args.total_splits
    }

    # Create the dataset object
    stratified = PopulationDataset(info)

    # Build the 3D patches dataset
    stratified.create_hdf5_dataset(
        patch_size=tuple(args.patch_size),
        stride=tuple(args.stride)
    )


