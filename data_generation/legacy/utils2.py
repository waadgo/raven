import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from nibabel import processing as nibp
import pandas as pd
import os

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

def volshow(orig, n=120):
    # Crear un grid de 3 imagenes horizontales
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    # Mostrar la rebanada n de orig en cada imagen
    axes[0].imshow(orig[n, :, :]) # Rebanada en el eje 0
    axes[1].imshow(orig[:, n, :]) # Rebanada en el eje 1
    axes[2].imshow(orig[:, :, n]) # Rebanada en el eje 2
    # Ajustar el espacio entre las imagenes
    plt.tight_layout()
    # Calcular los valores estadísticos de orig
    max_val = np.max(orig) # Valor máximo
    min_val = np.min(orig) # Valor mínimo
    median_val = np.median(orig) # Valor mediano
    mean_val = np.mean(orig) # Valor medio
    # Crear una leyenda con los valores estadísticos
    legend = f"Max: {max_val}, Min: {min_val}, Median: {median_val}, Mean: {mean_val}"
    # Añadir la leyenda a la parte superior de la figura
    fig.suptitle(legend, fontsize=16)
    # Mostrar el grid con la leyenda
    plt.show()

def transform_sagittal(vol, coronal2sagittal=True):
    if coronal2sagittal:
        return np.moveaxis(vol, [0, 1, 2], [2, 1, 0])
    else:
        return np.moveaxis(vol, [0, 1, 2], [2, 1, 0])
def transform_axial(vol, coronal2axial=True):
    if coronal2axial:
        return np.moveaxis(vol, [0, 1, 2], [1, 2, 0])
    else:
        return np.moveaxis(vol, [0, 1, 2], [2, 0, 1])
def transform_coronal(vol, sagittal2coronal=True):
    """
    Function to transform volume into Sagittal axis and back
    :param np.ndarray vol: image volume to transform
    :param bool coronal2sagittal: transform from coronal to sagittal = True (default),
                                transform from sagittal to coronal = False
    :return: np.ndarray: transformed image volume
    """
    if sagittal2coronal:
        return np.moveaxis(vol, [0, 1, 2], [2, 0, 1])
    else:
        return np.moveaxis(vol, [1, 0, 2], [0, 1, 2])
    
def get_thick_slices(img_data, slice_thickness=3, anisotropic = False):
    """
    Function to extract thick slices from the image 
    (feed slice_thickness preceeding and suceeding slices to network, 
    denoise only middle one) Added a padding stage so all the images are the 
    :param np.ndarray img_data: 3D MRI image read in with nibabel 
    :param int slice_thickness: number of slices to stack on top and below slice of interest (default=3) 
    :param bool anisotropic: whether the image has different resolutions along different axes (default=True)
    :return: np.ndarray img_data_thick: image array containing the extracted slices
    """
    h, w, d = img_data.shape
    img_data_pad = np.expand_dims(np.pad(img_data, ((0, 0), (0, 0), (slice_thickness, slice_thickness)), mode='edge'),
                                  axis=3)
    img_data_thick = np.ndarray((h, w, d, 0), dtype=np.uint8)
    
    # if anisotropic:
    #     # If anisotropic is True, use only the middle slice and repeat it
    #     for slice_idx in range(2 * slice_thickness + 1):
    #         img_data_thick = np.append(img_data_thick, np.expand_dims(img_data, axis=3), axis=3)

    # else:
        # If anisotropic is False, use consecutive slices as usual
    for slice_idx in range(2 * slice_thickness + 1):
        img_data_thick = np.append(img_data_thick, img_data_pad[:, :, slice_idx:d + slice_idx, :], axis=3)

    return img_data_thick

def extract_bbox(orig, mask, patch_size=192):
    # Ensure mask is a boolean array
    mask = mask > 0
    # Find the bounding box of the non-zero elements in the mask
    H_min, H_max = np.where(mask.any(axis=(1, 2)))[0][[0, -1]]
    W_min, W_max = np.where(mask.any(axis=(0, 2)))[0][[0, -1]]
    D_min, D_max = np.where(mask.any(axis=(0, 1)))[0][[0, -1]]

    # Calculate the center of the bounding box
    H_center = (H_max + H_min) // 2
    W_center = (W_max + W_min) // 2
    D_center = (D_max + D_min) // 2

    # Calculate the start and end indices for each dimension
    H_start = max(0, H_center - patch_size // 2)
    W_start = max(0, W_center - patch_size // 2)
    D_start = max(0, D_center - patch_size // 2)

    H_end = H_start + patch_size
    W_end = W_start + patch_size
    D_end = D_start + patch_size

    # Adjust the start and end indices if they are out of bounds
    H_start, H_end = (max(0, H_end - orig.shape[0]), min(orig.shape[0], H_end)) if H_end > orig.shape[0] else (H_start, H_end)
    W_start, W_end = (max(0, W_end - orig.shape[1]), min(orig.shape[1], W_end)) if W_end > orig.shape[1] else (W_start, W_end)
    D_start, D_end = (max(0, D_end - orig.shape[2]), min(orig.shape[2], D_end)) if D_end > orig.shape[2] else (D_start, D_end)

    # Extract the region of interest
    orig_bbox = orig[H_start:H_end, W_start:W_end, D_start:D_end]

    # Calculate required padding for each dimension
    pad_dims = []
    for dim_size in orig_bbox.shape:
        total_pad = patch_size - dim_size
        if total_pad > 0:
            pad_before = total_pad // 2
            pad_after = total_pad - pad_before
            pad_dims.append((pad_before, pad_after))
        else:
            pad_dims.append((0, 0))

    # Apply padding
    orig_bbox_padded = np.pad(orig_bbox, pad_dims, mode='constant', constant_values=0)

    # Ensure the padded bbox has the correct shape
    assert orig_bbox_padded.shape == (patch_size, patch_size, patch_size), \
        f"Padded bbox shape {orig_bbox_padded.shape} does not match desired patch size {patch_size}"

    # If the bounding box is larger than the patch size, randomly select a patch within the bounding box
    if (H_max - H_min) > patch_size or (W_max - W_min) > patch_size or (D_max - D_min) > patch_size:
        H_rand_start = np.random.randint(H_min, H_max - patch_size + 1) if (H_max - H_min) > patch_size else H_start
        W_rand_start = np.random.randint(W_min, W_max - patch_size + 1) if (W_max - W_min) > patch_size else W_start
        D_rand_start = np.random.randint(D_min, D_max - patch_size + 1) if (D_max - D_min) > patch_size else D_start

        # Extract the random patch
        orig_bbox_padded = orig[H_rand_start:H_rand_start + patch_size,
                                W_rand_start:W_rand_start + patch_size,
                                D_rand_start:D_rand_start + patch_size]

    # After extracting the random patch, apply padding again to ensure the correct shape
    pad_dims = []
    for dim_size in orig_bbox_padded.shape:
        total_pad = patch_size - dim_size
        if total_pad > 0:
            pad_before = total_pad // 2
            pad_after = total_pad - pad_before
            pad_dims.append((pad_before, pad_after))
        else:
            pad_dims.append((0, 0))

    # Apply padding if needed
    orig_bbox_padded = np.pad(orig_bbox_padded, pad_dims, mode='constant', constant_values=0)

    # Ensure the final patch has the correct shape
    assert orig_bbox_padded.shape == (patch_size, patch_size, patch_size), \
        f"Final patch shape {orig_bbox_padded.shape} does not match desired patch size {patch_size}"

    return orig_bbox_padded

# def get_splits(csv_path, nsplits):
#     """
#     Returns the indices of the splits of each csv file to be created
#     """
#     paths = pd.read_csv(csv_path) 
#     num_vols = len(paths)
#     print(f'Total number of volumes found for the current dataset: {num_vols}')
#     split_size = num_vols // nsplits
#     split_size_last = split_size + num_vols%nsplits #add the module to the last split
#     split_indices = [0]
#     for curr_split in np.arange(nsplits-1):
#         last_index = split_indices[-1]
#         new_index = last_index + split_size
#         split_indices = np.append(split_indices, new_index)
#     split_indices = np.append(split_indices, split_indices[-1] + split_size_last)
#     print('The selected splits are the following ....')
#     idx = 0
#     for index in split_indices:
#         print(f'=== INDEX {idx+1}: {index} ===')
#         idx += 1
#     return split_indices.astype(np.uint8)

def get_splits(csv_path, nsplits):
    """
    Returns the indices of the splits of each csv file to be created.
    """
    paths = pd.read_csv(csv_path) 
    num_vols = len(paths)
    print(f'Total number of volumes found for the current dataset: {num_vols}')
    
    # Handle single split case
    if nsplits == 1:
        return np.array([0, num_vols])
    
    # Calculate split sizes
    split_size = num_vols // nsplits
    split_size_last = split_size + num_vols % nsplits  # Add the remainder to the last split

    # Generate split indices
    split_indices = [0]
    for curr_split in range(nsplits - 1):
        new_index = split_indices[-1] + split_size
        split_indices.append(new_index)
    split_indices.append(split_indices[-1] + split_size_last)

    # Debugging output
    print('The selected splits are the following ....')
    for idx, index in enumerate(split_indices):
        print(f'=== INDEX {idx + 1}: {index} ===')

    return np.array(split_indices, dtype=np.uint32)


def is_idx_within_split(idx, current_split, split_indices, nsplits):
    valid_range = np.arange(split_indices[current_split], split_indices[current_split + 1])
    if idx in valid_range:
        return True
    else:
        return False

def get_new_fname(dataset_name, split, nsplits):
    directory = os.path.dirname(dataset_name)
    base_filename = os.path.splitext(os.path.basename(dataset_name))[0]
    extension = os.path.splitext(dataset_name)[1]
    new_name = os.path.join(directory, base_filename + f'_split_{split+1}_outof_{nsplits}' + extension)
    return new_name
    
