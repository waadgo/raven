import os
import time
import h5py
import numpy as np
import os
import csv
from utils2 import transform_coronal, transform_axial, get_thick_slices, load_image_masked, volshow, extract_bbox, get_splits, is_idx_within_split, get_new_fname
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
  
# Class to create hdf5-file
class PopulationDataset:
    """
    Class to load all images in a directory into a hdf5-file.
    """

    def __init__(self, params):
        self.csv_file = params["csv_file"]
        self.dataset_name = params["dataset_name"]
        self.dataset_path = params["dataset_path"]
        self.z_upfactor = params["z_upfactor"]
        self.im_threshold = params["im_threshold"]
        self.total_splits = params["total_splits"]

    def create_hdf5_dataset(self, patch_size=192):
        start_d = time.time()

        if not os.path.exists(self.dataset_path):
            os.mkdir(self.dataset_path)
            print("Created folder " + self.dataset_path)

        split_indices = get_splits(self.csv_file, self.total_splits)

        for current_split in np.arange(self.total_splits):
            with open(self.csv_file, mode='r') as file:
                csv_reader = csv.reader(file)
                idx = 0
                orig_dataset_imgs = np.ndarray(
                    shape=(patch_size, patch_size, 0, self.z_upfactor * 5),
                    dtype=np.uint8
                )
                subjects = []
                orig_zooms_x = []
                orig_zooms_y = []
                orig_zooms_z = []

                print(f'Processing split {current_split + 1} out of {self.total_splits} within range [{split_indices[current_split]}, {split_indices[current_split + 1] - 1}] ...')

                for current_subject in csv_reader:
                    if is_idx_within_split(idx, current_split, split_indices, self.total_splits):
                        print(f'The ordered file number {idx + 1} was found within the current range...')
                        try:
                            current_subject_fpath = current_subject[0]  # Assuming the full path is in the first column
                            print(f"Processing file: {current_subject_fpath}")
                            start = time.time()
                            print("Volume Nr: {} Processing MRI Data from {}".format(idx + 1, current_subject_fpath))
                            zoom, orig, mask = load_image_masked(current_subject_fpath, im_threshold=self.im_threshold)
                            axis = ['axial', 'coronal', 'sagittal']
                            plane = np.random.choice(axis)
                            print(f'Processing using plane {plane}')
                            if plane == 'coronal':
                                orig = transform_coronal(orig)
                                mask = transform_coronal(mask)
                                orig_zoom_x = zoom[2]
                                orig_zoom_y = zoom[0]
                                orig_zoom_z = zoom[1]
                            elif plane == 'axial':
                                orig = transform_axial(orig)
                                mask = transform_axial(mask)
                                orig_zoom_x = zoom[0]
                                orig_zoom_y = zoom[1]
                                orig_zoom_z = zoom[2]
                            else:
                                orig_zoom_x = zoom[1]
                                orig_zoom_y = zoom[2]
                                orig_zoom_z = zoom[0]

                            orig = extract_bbox(orig, mask, patch_size=patch_size)
                            shape_out = orig.shape
                            if shape_out != (patch_size, patch_size, patch_size):
                                print(f'ERROR: Shape of the output bbox is {shape_out}')
                            # Create Thick Slices, filter out blanks
                            orig = get_thick_slices(orig, self.z_upfactor * 5 // 2)
                            num_thick_slices = orig.shape[2]
                            orig_dataset_imgs = np.append(orig_dataset_imgs, orig, axis=2)
                            orig_zooms_x = np.append(orig_zooms_x, np.repeat(orig_zoom_x, num_thick_slices))
                            orig_zooms_y = np.append(orig_zooms_y, np.repeat(orig_zoom_y, num_thick_slices))
                            orig_zooms_z = np.append(orig_zooms_z, np.repeat(orig_zoom_z, num_thick_slices))
                            sub_name = os.path.basename(current_subject_fpath)
                            subjects.append(sub_name.encode("ascii", "ignore"))
                            end = time.time() - start
                            print("Volume: {} Finished Data Reading and Appending in {:.3f} seconds.".format(idx + 1, end))
                        except Exception as e:
                            print("Volume: {} Failed Reading Data. Error: {}".format(idx + 1, e))
                            pass
                    # else:
                    #     # print(f'The ordered file number {idx + 1} was not found within the current range. Reading next file...')
                    idx += 1  # Increment idx after processing each subject

            orig_dataset_imgs = np.transpose(orig_dataset_imgs, (2, 0, 1, 3))
            current_hdf5_fname = os.path.join(self.dataset_path, self.dataset_name)
            current_hdf5_fname = get_new_fname(current_hdf5_fname, current_split, self.total_splits)
            print(f'Saving the current dataset into: {current_hdf5_fname} ...')
            with h5py.File(current_hdf5_fname, "w") as hf:
                hf.create_dataset('orig_dataset_imgs', data=orig_dataset_imgs, compression='gzip')
                hf.create_dataset("orig_zooms_x", data=orig_zooms_x, compression='gzip')
                hf.create_dataset("orig_zooms_y", data=orig_zooms_y, compression='gzip')
                hf.create_dataset("orig_zooms_z", data=orig_zooms_z, compression='gzip')
                dt = h5py.special_dtype(vlen=str)
                hf.create_dataset("subject", data=subjects, dtype=dt, compression="gzip")
            end_d = time.time() - start_d
            print("Successfully written {} in {:.3f} seconds.".format(current_hdf5_fname, end_d))

if __name__ == "__main__":

    import argparse
    import os
    # Training settings
    parser = argparse.ArgumentParser(description='HDF5-Creation')
    parser.add_argument('--hdf5_name', type=str, default="AOMICID1000_train.hdf5",
                        help='name of hdf5-dataset')
    parser.add_argument('--hdf5_path', type=str, default=os.path.join("/data/dadmah/gonwal2/Documents/SuperResolution/datasets/RAVEN_v5/train/"),
                        help='path of hdf5-dataset')
    parser.add_argument('--z_upfactor', type=int, default=3, help="Downscaling->Upscaling factor in the perpendicular direction of the slice for training")
    parser.add_argument('--csv_file_images', type=str, default="/data/dadmah/gonwal2/Documents/datasets/Datasets_raw/ALL_pp1_datasplit_csvs/AOMICID1000_train.csv", help="Csv-file listing subjects to include in file")
    parser.add_argument('--patch_size', type=int, default = 192, 
                        help="Size of the generated square-shaped patch. The patch will be centered in the bounding box generated by the available mask")
    parser.add_argument('--intensity_threshold', type=float, default = 15,
                        help="Minimum intensity to mask the brain images in the current dataset")
    parser.add_argument('--total_splits', type = int, default=10, 
                        help = "Some datasets need to be split into multiple subparts due to RAM memory limitations. To deal with this, we need to split the hdf5 files in multiple files and do a pseudo-epochs training")
    args = parser.parse_args()
    info = {"dataset_name": args.hdf5_name, "dataset_path": args.hdf5_path, 
                      "z_upfactor": args.z_upfactor, "patch_size": args.patch_size,
                      "csv_file": args.csv_file_images, "im_threshold": args.intensity_threshold,
                      "total_splits": args.total_splits}

    stratified = PopulationDataset(info)
    stratified.create_hdf5_dataset(patch_size = args.patch_size)

