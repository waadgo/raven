# -*- coding: utf-8 -*-
"""
Created on Thu Mar 30 10:51:23 2023

@author: walte
"""

import nibabel as nib
import numpy as np
import scipy.ndimage

def vol2vol(mov_path, targ_path, out_path, interp='nearest'):
  # Load the input and target volumes
  mov_img = nib.load(mov_path)
  targ_img = nib.load(targ_path)
  # Get the data arrays of the volumes
  mov_data = mov_img.get_fdata()
  targ_data = targ_img.get_fdata()
  # Get the shape and affine of the target volume
  targ_shape = targ_data.shape
  targ_affine = targ_img.affine
  # Get the inverse affine of the input volume
  mov_affine_inv = np.linalg.inv(mov_img.affine)
  # Create a coordinate grid for the target volume
  i, j, k = np.meshgrid(np.arange(targ_shape[0]), np.arange(targ_shape[1]), np.arange(targ_shape[2]), indexing='ij')
  coords = np.array([i.ravel(), j.ravel(), k.ravel()])
  # Apply the target affine to get scanner coordinates
  coords = nib.affines.apply_affine(targ_affine, coords)
  # Apply the inverse input affine to get input voxel coordinates
  coords = nib.affines.apply_affine(mov_affine_inv, coords)
  # Resample the input volume using interpolation and coordinate map
  resampled_data = scipy.ndimage.map_coordinates(mov_data, coords, order=interp=='nearest', mode='nearest')
  # Reshape the resampled data to match the target shape
  resampled_data = resampled_data.reshape(targ_shape)
  # Create a new nifti image object with the resampled data and the target affine and header
  resampled_img = nib.Nifti1Image(resampled_data, targ_affine, targ_img.header)
  # Save the resampled image to a file
  nib.save(resampled_img, out_path)
  