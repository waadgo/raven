#utils
import collections
import os
import tarfile
import urllib
import zipfile
from pathlib import Path
from torch.utils.data import Dataset
import h5py
import numpy as np
import torch
from taming.data.helper_types import Annotation
# from torch._six import string_classes
from torch.utils.data._utils.collate import np_str_obj_array_pattern, default_collate_err_msg_format
from tqdm import tqdm
from typing import List

class AsegDatasetWithAugmentation3D_v2(Dataset):
    """3‑D HDF5 dataset with optional lazy loading, transforms and **random
    volumetric cropping**.

    Parameters
    ----------
    dataset_paths_files : list[str]
        Paths to .hdf5 files **or** .txt files that list .hdf5 files.
    transforms : callable or None
        Optional transform applied **after** cropping and scaling to [-1,1].
    is_val : bool
        Flag kept for API compatibility; no special logic inside.
    lazy_loading : bool
        If True, read each sample on demand. If False, load everything into
        RAM at __init__.
    crop_size : tuple[int,int,int]
        Desired (H, W, D) crop. Default (64,64,32). If any dimension is
        None or larger than the source size, that axis is left uncropped.
    """

    def __init__(self, dataset_paths_files, transforms=None, is_val=False,
                 lazy_loading=False, crop_size=(192, 192, 32),
                 return_synthseg=False, synthseg_dataset_keys=None,
                 normalize_synthseg=True):
        super().__init__()
        self.transforms = transforms
        self.is_val = is_val
        self.lazy = lazy_loading
        self.crop_size = crop_size  # (H, W, D) for convenience
        self.return_synthseg = return_synthseg
        self.normalize_synthseg = normalize_synthseg
        self.synthseg_dataset_keys = synthseg_dataset_keys or ["synthseg_probs", "synthseg_mask", "synthseg"]
        self._warned_missing_synthseg = False

        # --------------- collect file paths ---------------------------------
        self.dataset_paths: List[str] = []
        for path in dataset_paths_files:
            if path.endswith(".txt"):
                with open(path, "r", encoding="utf-8") as f:
                    self.dataset_paths += [ln.strip() for ln in f if ln.strip()]
            elif path.endswith(".hdf5"):
                self.dataset_paths.append(path)
            else:
                print(f"[AsegDataset] Skip unrecognised path: {path}")

        # --------------- count samples per file -----------------------------
        self.sample_counts, self.cumulative_counts = [], []
        self.total_samples = 0
        for fp in self.dataset_paths:
            try:
                with h5py.File(fp, "r") as hf:
                    n = hf["orig_dataset_imgs"].shape[0]
            except Exception as e:
                print(f"[AsegDataset] Could not open {fp}: {e}")
                n = 0
            self.sample_counts.append(n)
            self.total_samples += n
            self.cumulative_counts.append(self.total_samples)
            print(f"[AsegDataset] {n} samples in {fp}")

        # --------------- eager load if requested ---------------------------
        self.in_memory_data = []
        if not self.lazy:
            print("[AsegDataset] Non‑lazy mode: loading into RAM …")
            for fp in self.dataset_paths:
                try:
                    with h5py.File(fp, "r") as hf:
                        imgs   = hf["orig_dataset_imgs"][:]
                        zx, zy, zz = hf["orig_zooms_x"][:], hf["orig_zooms_y"][:], hf["orig_zooms_z"][:]
                        subj   = hf["subject"][:] if "subject" in hf else [b""] * len(imgs)
                        for i in range(len(imgs)):
                            synthseg_sample = None
                            if self.return_synthseg:
                                synthseg_sample = self._load_synthseg_from_file(hf, i)
                            self.in_memory_data.append({
                                "img": imgs[i],
                                "zoom": [zx[i], zy[i], zz[i]],
                                "subject": subj[i],
                                "synthseg": synthseg_sample
                            })
                except Exception as e:
                    print(f"[AsegDataset] Error loading {fp}: {e}")
            self.total_samples = len(self.in_memory_data)
            print(f"[AsegDataset] Loaded {self.total_samples} samples into memory.")

    # ---------------------------------------------------------------------
    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.total_samples:
            raise IndexError(idx)

        # ---------- fetch sample ------------------------------------------
        if self.lazy:
	    #print(r'The shape will be {self.crop_size}')
            file_idx = self._file_index(idx)
            local_idx = idx if file_idx == 0 else idx - self.cumulative_counts[file_idx-1]
            fp = self.dataset_paths[file_idx]
            with h5py.File(fp, "r") as hf:
                img  = hf['orig_dataset_imgs'][local_idx]
                zx, zy, zz = (hf['orig_zooms_x'][local_idx],
                               hf['orig_zooms_y'][local_idx],
                               hf['orig_zooms_z'][local_idx])
                subj = hf['subject'][local_idx] if 'subject' in hf else b""
                synthseg = self._load_synthseg_from_file(hf, local_idx) if self.return_synthseg else None
        else:
            sample = self.in_memory_data[idx]
            img, (zx, zy, zz), subj = sample['img'], sample['zoom'], sample['subject']
            synthseg = sample.get("synthseg") if self.return_synthseg else None
        # ──────────────────────────────────────────────────────────────────
        #   NEW: Add print statements for debugging shapes
        # ──────────────────────────────────────────────────────────────────
        # This will only print for the first 5 samples loaded by the dataloader
        if idx < 100:
            print(f"--- Sample index: {idx} ---")
            # The 'img' is a NumPy array here, before cropping
            print(f"Shape BEFORE crop: {img.shape} (Format appears to be D, H, W)")
        # ---------- random crop ------------------------------------------
        crop_slices = self._compute_random_crop_slices(img.shape)
        img = self._apply_crop(img, crop_slices)
        if synthseg is not None:
            synthseg = self._apply_crop(synthseg, crop_slices)
        # ──────────────────────────────────────────────────────────────────
        #   NEW: Add print statement after cropping
        # ──────────────────────────────────────────────────────────────────
        if idx < 100:
            # The 'img' is still a NumPy array, now potentially cropped
            print(f"Shape AFTER crop:  {img.shape}")
            print("-" * 25) # Separator for clarity
        # ──────────────────────────────────────────────────────────────────
        # ---------- scale & to tensor ------------------------------------
        img = (img.astype(np.float32) / 255.0) * 2.0 - 1.0
        img_t = torch.from_numpy(img).float()
        if self.transforms:
            img_t = self.transforms(img_t)

        sample_dict = {"image": img_t, "zoom": [zx, zy, zz], "subject": subj}
        if self.return_synthseg:
            synthseg_arr = self._prepare_synthseg_array(synthseg, img.shape)
            sample_dict["synthseg"] = torch.from_numpy(synthseg_arr)

        return sample_dict

    # ==================== helpers ========================================
    def _file_index(self, idx):
        lo, hi = 0, len(self.cumulative_counts)-1
        while lo <= hi:
            mid = (lo+hi)//2
            if idx < self.cumulative_counts[mid]:
                if mid == 0 or idx >= self.cumulative_counts[mid-1]:
                    return mid
                hi = mid-1
            else:
                lo = mid+1
        raise RuntimeError("Index mapping failed")

    def _compute_random_crop_slices(self, vol_shape):
        d, h, w = vol_shape  # Original order (D,H,W)
        crop_h, crop_w, crop_d = self.crop_size[0], self.crop_size[1], self.crop_size[2]

        crop_h = min(crop_h, h)
        crop_w = min(crop_w, w)
        crop_d = min(crop_d, d)

        h0 = np.random.randint(0, h - crop_h + 1) if h > crop_h else 0
        w0 = np.random.randint(0, w - crop_w + 1) if w > crop_w else 0
        d0 = np.random.randint(0, d - crop_d + 1) if d > crop_d else 0

        return (slice(d0, d0 + crop_d), slice(h0, h0 + crop_h), slice(w0, w0 + crop_w))

    def _apply_crop(self, vol, crop_slices):
        if vol is None:
            return None
        if vol.ndim == 3:
            return vol[crop_slices]
        if vol.ndim == 4:
            return vol[(slice(None),) + crop_slices]
        return vol

    def _load_synthseg_from_file(self, hf, idx):
        for key in self.synthseg_dataset_keys:
            if key in hf:
                try:
                    return hf[key][idx]
                except Exception as exc:
                    print(f"[AsegDataset] Failed reading SynthSeg key '{key}': {exc}")
                    return None
        return None

    def _prepare_synthseg_array(self, synthseg, spatial_shape):
        target = spatial_shape
        if synthseg is None:
            if not self._warned_missing_synthseg:
                print("[AsegDataset] SynthSeg priors requested but not found; returning zeros.")
                self._warned_missing_synthseg = True
            return np.zeros((1, target[0], target[1], target[2]), dtype=np.float32)

        arr = np.asarray(synthseg)
        if arr.ndim == 3:
            arr = arr[None, ...]
        arr = arr.astype(np.float32, copy=False)
        if self.normalize_synthseg and arr.max() > 0:
            arr = arr / arr.max()
        return arr


class AsegDatasetWithAugmentation3D(Dataset):
    """
    Class for loading multiple HDF5 files (paths read from text files) with optional augmentations (transforms),
    implementing two modes:
      1) Non-lazy loading (default): load all patches into RAM at initialization.
      2) Lazy loading: read each patch on-the-fly, minimizing RAM usage.

    Returns samples as a dict with:
      {
         'image':  <Tensor in shape (Dx, Dy, Dz) scaled to [-1, 1]>,
         'zoom':   [zoom_x, zoom_y, zoom_z],
         'subject': <bytes> or an empty bytes if not present
      }
    """

    def __init__(self, dataset_paths_files, transforms=None, is_val=False, lazy_loading=False):
        """
        :param dataset_paths_files: List of paths to text files or direct .hdf5 files.
                                    Each text file should contain one HDF5 file path per line.
        :param transforms: Optional transformations to apply on the data (after scaling to [-1,1]).
        :param is_val: Boolean flag to indicate if this is a validation dataset (unused here, just for consistency).
        :param lazy_loading: If False (default), load all data at initialization into RAM.
                             If True, read on-demand from disk.
        """
        super().__init__()
        self.transforms = transforms
        self.is_val = is_val
        self.lazy = lazy_loading  # True => on-the-fly reading; False => load into RAM

        # Collect HDF5 file paths
        self.dataset_paths = []
        for path in dataset_paths_files:
            if path.endswith('.txt'):
                # This path is a text file listing multiple .hdf5 paths
                with open(path, 'r', encoding='utf-8') as f:
                    hdf5_paths = [line.strip() for line in f if line.strip()]
                    self.dataset_paths.extend(hdf5_paths)
            elif path.endswith('.hdf5'):
                # Direct .hdf5 file
                self.dataset_paths.append(path)
            else:
                print(f"Warning: Unrecognized file type for path {path}. Skipping.")

        # For indexing: how many samples each file has
        self.sample_counts = []
        self.cumulative_counts = []
        self.total_samples = 0

        # Optionally store everything in memory (non-lazy)
        self.in_memory_data = []  # each item => {'img': <np array>, 'zoom': [...], 'subject': <bytes>}

        # Determine sample counts from each file
        for dataset_path in self.dataset_paths:
            try:
                with h5py.File(dataset_path, "r") as hf:
                    # We'll assume the dataset is "orig_dataset_imgs"
                    num_samples = hf['orig_dataset_imgs'].shape[0]
            except Exception as e:
                print(f"Failed to read {dataset_path}: {e}")
                num_samples = 0

            self.sample_counts.append(num_samples)
            self.total_samples += num_samples
            self.cumulative_counts.append(self.total_samples)
            print(f"Found {num_samples} samples in {dataset_path}")

        print(f"Total samples across all HDF5 files = {self.total_samples}")

        # If not lazy => read all into RAM now
        if not self.lazy:
            print("Non-lazy loading mode: reading all data into RAM...")
            for dataset_path in self.dataset_paths:
                try:
                    with h5py.File(dataset_path, "r") as hf:
                        imgs = hf['orig_dataset_imgs'][:]  # shape: (N, D, H, W) or similar
                        zooms_x = hf['orig_zooms_x'][:]
                        zooms_y = hf['orig_zooms_y'][:]
                        zooms_z = hf['orig_zooms_z'][:]
                        if "subject" in hf:
                            subjects = hf["subject"][:]
                        else:
                            subjects = [b""] * len(imgs)

                        for i in range(len(imgs)):
                            self.in_memory_data.append({
                                'img': imgs[i],
                                'zoom': [zooms_x[i], zooms_y[i], zooms_z[i]],
                                'subject': subjects[i]
                            })
                except Exception as e:
                    print(f"Error loading data from {dataset_path}: {e}")
                    continue

            # Confirm total samples matches what we loaded
            self.total_samples = len(self.in_memory_data)
            print(f"In-memory data loaded: {self.total_samples} total samples.")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, index):
        if index < 0 or index >= self.total_samples:
            raise IndexError(f"Index {index} out of range for dataset of size {self.total_samples}")

        if self.lazy:
            # Lazy: figure out which file to read from
            file_idx = self._find_file_index(index)
            if file_idx is None:
                raise IndexError(f"Index {index} not mapped to any file.")
            if file_idx == 0:
                local_idx = index
            else:
                local_idx = index - self.cumulative_counts[file_idx - 1]

            dataset_path = self.dataset_paths[file_idx]
            try:
                with h5py.File(dataset_path, "r") as hf:
                    img = hf['orig_dataset_imgs'][local_idx]
                    zoom_x = hf['orig_zooms_x'][local_idx]
                    zoom_y = hf['orig_zooms_y'][local_idx]
                    zoom_z = hf['orig_zooms_z'][local_idx]
                    if 'subject' in hf:
                        subject = hf['subject'][local_idx]
                    else:
                        subject = b""
            except KeyError as e:
                raise KeyError(f"Key {e} not found in file {dataset_path}")
            except Exception as e:
                raise RuntimeError(f"Error accessing data in {dataset_path}: {e}")

        else:
            # Non-lazy: read from memory
            sample = self.in_memory_data[index]
            img = sample['img']
            zoom_x, zoom_y, zoom_z = sample['zoom']
            subject = sample['subject']

        # Convert from [0..255] to [-1..1]
        img = self._scale_patch_to_neg1pos1(img)

        # Convert to torch (float32), apply transforms if any
        img_t = torch.from_numpy(img).float()
        if self.transforms is not None:
            img_t = self.transforms(img_t)

        # Return dictionary (main script expects 'image' key)
        return {
            'image':   img_t,                # (D, H, W) in [-1, 1]
            'zoom':    [zoom_x, zoom_y, zoom_z],
            'subject': subject
        }

    def _find_file_index(self, index):
        """Binary search for which file contains the sample `index`."""
        left, right = 0, len(self.cumulative_counts) - 1
        while left <= right:
            mid = (left + right) // 2
            if index < self.cumulative_counts[mid]:
                if mid == 0 or index >= self.cumulative_counts[mid - 1]:
                    return mid
                right = mid - 1
            else:
                left = mid + 1
        return None

    def _scale_patch_to_neg1pos1(self, patch):
        """
        Scale patch from [0..255] -> [0..1] -> [-1..1].
        """
        patch = patch.astype(np.float32)
        patch = patch / 255.0
        patch = (patch * 2.0) - 1.0
        return patch

    def get_subject_names(self):
        """
        Gather 'subject' fields from all files or from memory.
        """
        if not self.lazy:
            # We already have them in memory
            return np.array([s['subject'] for s in self.in_memory_data], dtype=object)
        else:
            # Need to read from each file
            all_subjects = []
            for path in self.dataset_paths:
                try:
                    with h5py.File(path, "r") as hf:
                        if "subject" in hf:
                            subjects = np.array(hf["subject"][:])
                            all_subjects.append(subjects)
                        else:
                            print(f"'subject' not found in {path}")
                except Exception as e:
                    print(f"Error reading 'subject' from {path}: {e}")

            if len(all_subjects) > 0:
                return np.concatenate(all_subjects, axis=0)
            else:
                return np.array([])

    def concatenate_Thick_GT(self, lr, hr):
        """
        Example method: concatenates low-res 'lr' and high-res 'hr' for demonstration.
        Expects shape alignment. Usually not used in standard dataset ops.
        """
        hr = torch.from_numpy(hr).float()
        hr2 = torch.unsqueeze(hr, 0)
        lr = torch.from_numpy(lr)
        lrhr = torch.cat([hr2, lr], 0)
        return lrhr


class AsegDatasetWithAugmentation(Dataset):
    """
    Dataset class for loading data from multiple HDF5 files with optional augmentations.
    Implements lazy loading to manage limited RAM by loading only the required HDF5 file per access.
    """
    def __init__(self, dataset_paths, transforms=None):
        """
        Initializes the dataset with a list of HDF5 file paths.

        :param dataset_paths: List of HDF5 file paths.
        :param transforms: Transformations to apply on the data.
        """
        self.transforms = transforms
        self.dataset_paths = dataset_paths  # List of HDF5 file paths
        self.sample_counts = []              # Number of samples per HDF5 file
        self.cumulative_counts = []          # Cumulative sample counts for indexing
        self.total_samples = 0               # Total number of samples across all HDF5 files

        # Gather sample counts from all HDF5 files
        for dataset_path in self.dataset_paths:
            try:
                with h5py.File(dataset_path, "r") as hf:
                    num_samples = hf['orig_dataset_imgs'].shape[0]  # Assuming 'orig_dataset_imgs' dataset exists
                    self.sample_counts.append(num_samples)
                    self.total_samples += num_samples
                    self.cumulative_counts.append(self.total_samples)
                    print(f"Loaded {num_samples} samples from {dataset_path}.")
            except Exception as e:
                print(f"Failed to load {dataset_path}: {e}")

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return self.total_samples

    def __getitem__(self, index):
        """
        Retrieves the image corresponding to the given index.

        :param index: Index of the sample to retrieve.
        :return: Dictionary containing the image.
        """
        if index < 0 or index >= self.total_samples:
            raise IndexError(f"Index {index} out of range for dataset of size {self.total_samples}.")

        # Determine which HDF5 file the index belongs to
        file_idx = self._find_file_index(index)
        if file_idx is None:
            raise IndexError(f"Index {index} could not be mapped to any HDF5 file.")

        # Calculate the local index within the selected HDF5 file
        if file_idx == 0:
            local_idx = index
        else:
            local_idx = index - self.cumulative_counts[file_idx - 1]

        # Retrieve the image data
        try:
            with h5py.File(self.dataset_paths[file_idx], "r") as hf:
                img = hf['orig_dataset_imgs'][local_idx]
        except KeyError:
            raise KeyError(f"'orig_dataset_imgs' dataset not found in {self.dataset_paths[file_idx]}")
        except Exception as e:
            raise RuntimeError(f"Error accessing data in {self.dataset_paths[file_idx]}: {e}")

        # Preprocess the image
        img = self._get_patch(img)

        # Apply transformations if any
        if self.transforms is not None:
            img = self.transforms(img)

        return {'image': img}

    def _get_patch(self, img):
        """
        Reorders the axes and scales the image to the range [-1, 1].

        :param img: Original image array.
        :return: Preprocessed image array.
        """
        # Reorder axes from (channels, depth, height, width) to (height, width, channels)
        img = np.moveaxis(img, (0, 1, 2), (2, 1, 0))
        img = img / 255.0  # Scale to [0, 1]
        img = (img * 2.0) - 1  # Scale to [-1, 1]
        return img

    def _find_file_index(self, index):
        """
        Determines which HDF5 file the given global index belongs to.

        :param index: Global index across all HDF5 files.
        :return: Index of the HDF5 file in self.dataset_paths.
        """
        # Binary search for efficiency
        left, right = 0, len(self.cumulative_counts) - 1
        while left <= right:
            mid = (left + right) // 2
            if index < self.cumulative_counts[mid]:
                if mid == 0 or index >= self.cumulative_counts[mid - 1]:
                    return mid
                right = mid - 1
            else:
                left = mid + 1
        return None

    def __del__(self):
        """Ensures that all HDF5 file handles are properly closed."""
        # Not needed anymore since we're opening files on-the-fly
        pass

    def get_subject_names(self):
        """
        Retrieves all subject names across the dataset.

        :return: Numpy array of subject names.
        """
        subjects = []
        for path in self.dataset_paths:
            try:
                with h5py.File(path, "r") as hf:
                    subjects.append(np.array(hf.get("subject")[:]))
            except KeyError:
                print(f"'subject' dataset not found in {path}.")
            except Exception as e:
                print(f"Error accessing 'subject' dataset in {path}: {e}")
        if subjects:
            return np.concatenate(subjects, axis=0)
        else:
            return np.array([])

    def concatenate_Thick_GT(self, lr, hr):
        """
        Concatenates low-resolution and high-resolution ground truth tensors.

        :param lr: Low-resolution tensor.
        :param hr: High-resolution tensor.
        :return: Concatenated tensor.
        """
        hr = torch.from_numpy(hr).float()
        hr2 = torch.unsqueeze(hr, 0)
        lr = torch.from_numpy(lr)
        lrhr = torch.cat([hr2, lr], 0)  # First arrays are lr, last is hr
        return lrhr
    
def unpack(path):
    if path.endswith("tar.gz"):
        with tarfile.open(path, "r:gz") as tar:
            tar.extractall(path=os.path.split(path)[0])
    elif path.endswith("tar"):
        with tarfile.open(path, "r:") as tar:
            tar.extractall(path=os.path.split(path)[0])
    elif path.endswith("zip"):
        with zipfile.ZipFile(path, "r") as f:
            f.extractall(path=os.path.split(path)[0])
    else:
        raise NotImplementedError(
            "Unknown file extension: {}".format(os.path.splitext(path)[1])
        )


def reporthook(bar):
    """tqdm progress bar for downloads."""

    def hook(b=1, bsize=1, tsize=None):
        if tsize is not None:
            bar.total = tsize
        bar.update(b * bsize - bar.n)

    return hook


def get_root(name):
    base = "data/"
    root = os.path.join(base, name)
    os.makedirs(root, exist_ok=True)
    return root


def is_prepared(root):
    return Path(root).joinpath(".ready").exists()


def mark_prepared(root):
    Path(root).joinpath(".ready").touch()


def prompt_download(file_, source, target_dir, content_dir=None):
    targetpath = os.path.join(target_dir, file_)
    while not os.path.exists(targetpath):
        if content_dir is not None and os.path.exists(
            os.path.join(target_dir, content_dir)
        ):
            break
        print(
            "Please download '{}' from '{}' to '{}'.".format(file_, source, targetpath)
        )
        if content_dir is not None:
            print(
                "Or place its content into '{}'.".format(
                    os.path.join(target_dir, content_dir)
                )
            )
        input("Press Enter when done...")
    return targetpath


def download_url(file_, url, target_dir):
    targetpath = os.path.join(target_dir, file_)
    os.makedirs(target_dir, exist_ok=True)
    with tqdm(
        unit="B", unit_scale=True, unit_divisor=1024, miniters=1, desc=file_
    ) as bar:
        urllib.request.urlretrieve(url, targetpath, reporthook=reporthook(bar))
    return targetpath


def download_urls(urls, target_dir):
    paths = dict()
    for fname, url in urls.items():
        outpath = download_url(fname, url, target_dir)
        paths[fname] = outpath
    return paths


def quadratic_crop(x, bbox, alpha=1.0):
    """bbox is xmin, ymin, xmax, ymax"""
    im_h, im_w = x.shape[:2]
    bbox = np.array(bbox, dtype=np.float32)
    bbox = np.clip(bbox, 0, max(im_h, im_w))
    center = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    l = int(alpha * max(w, h))
    l = max(l, 2)

    required_padding = -1 * min(
        center[0] - l, center[1] - l, im_w - (center[0] + l), im_h - (center[1] + l)
    )
    required_padding = int(np.ceil(required_padding))
    if required_padding > 0:
        padding = [
            [required_padding, required_padding],
            [required_padding, required_padding],
        ]
        padding += [[0, 0]] * (len(x.shape) - 2)
        x = np.pad(x, padding, "reflect")
        center = center[0] + required_padding, center[1] + required_padding
    xmin = int(center[0] - l / 2)
    ymin = int(center[1] - l / 2)
    return np.array(x[ymin : ymin + l, xmin : xmin + l, ...])


def custom_collate(batch):
    r"""source: pytorch 1.9.0, only one modification to original code """

    elem = batch[0]
    elem_type = type(elem)
    if isinstance(elem, torch.Tensor):
        out = None
        if torch.utils.data.get_worker_info() is not None:
            # If we're in a background process, concatenate directly into a
            # shared memory tensor to avoid an extra copy
            numel = sum([x.numel() for x in batch])
            storage = elem.storage()._new_shared(numel)
            out = elem.new(storage)
        return torch.stack(batch, 0, out=out)
    elif elem_type.__module__ == 'numpy' and elem_type.__name__ != 'str_' \
            and elem_type.__name__ != 'string_':
        if elem_type.__name__ == 'ndarray' or elem_type.__name__ == 'memmap':
            # array of string classes and object
            if np_str_obj_array_pattern.search(elem.dtype.str) is not None:
                raise TypeError(default_collate_err_msg_format.format(elem.dtype))

            return custom_collate([torch.as_tensor(b) for b in batch])
        elif elem.shape == ():  # scalars
            return torch.as_tensor(batch)
    elif isinstance(elem, float):
        return torch.tensor(batch, dtype=torch.float64)
    elif isinstance(elem, int):
        return torch.tensor(batch)
    elif isinstance(elem, str):
        return batch
    elif isinstance(elem, collections.abc.Mapping):
        return {key: custom_collate([d[key] for d in batch]) for key in elem}
    elif isinstance(elem, tuple) and hasattr(elem, '_fields'):  # namedtuple
        return elem_type(*(custom_collate(samples) for samples in zip(*batch)))
    if isinstance(elem, collections.abc.Sequence) and isinstance(elem[0], Annotation):  # added
        return batch  # added
    elif isinstance(elem, collections.abc.Sequence):
        # check to make sure that the elements in batch have consistent size
        it = iter(batch)
        elem_size = len(next(it))
        if not all(len(elem) == elem_size for elem in it):
            raise RuntimeError('each element in list of batch should be of equal size')
        transposed = zip(*batch)
        return [custom_collate(samples) for samples in transposed]

    raise TypeError(default_collate_err_msg_format.format(elem_type))


import matplotlib.pyplot as plt
import torch
def volshow(volume, save_path="snapshots", filename="volshow.png"):
    """
    Saves a 3D volume visualization as a 3x3 grid PNG file.
    
    The function accepts:
      - A 3D array of shape [H, W, D],
      - A 4D array of shape [B, H, W, D] (first sample used),
      - A 5D array of shape [B, C, H, W, D] (first sample, first channel used).
    
    For the selected 3D volume, it extracts slices at 25%, 50%, and 75% along each axis and 
    arranges them into a 3x3 grid:
      - Row 0: Slices along axis 0 (volume[slice, :, :])
      - Row 1: Slices along axis 1 (volume[:, slice, :])
      - Row 2: Slices along axis 2 (volume[:, :, slice])
    
    The resulting grid is saved as a PNG file in the specified directory.
    """
    # If input is a torch tensor, convert it to a NumPy array.
    if isinstance(volume, torch.Tensor):
        volume = volume.detach().cpu().numpy()
    
    # Handle batched shapes:
    if volume.ndim == 5:
        # Expected shape [B, C, H, W, D]; take first sample and first channel.
        volume = volume[0, 0, :, :, :]
    elif volume.ndim == 4:
        # Expected shape [B, H, W, D]; take first sample.
        volume = volume[0, :, :, :]
    elif volume.ndim != 3:
        raise ValueError("Input volume must be 3D, 4D, or 5D.")
    
    # Now volume is a 3D array of shape [H, W, D]
    H, W, D = volume.shape

    # Define slice indices at 25%, 50%, and 75% for each axis.
    idx_H = [int(H * 0.25), int(H * 0.5), int(H * 0.75)]
    idx_W = [int(W * 0.25), int(W * 0.5), int(W * 0.75)]
    idx_D = [int(D * 0.25), int(D * 0.5), int(D * 0.75)]

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    # Row 0: slices along axis 0
    for j, idx in enumerate(idx_H):
        img = volume[idx, :, :]
        axes[0, j].imshow(img, cmap='gray')
        axes[0, j].set_title(f"Axis 0, slice {idx}")
        axes[0, j].axis('off')
    
    # Row 1: slices along axis 1
    for j, idx in enumerate(idx_W):
        img = volume[:, idx, :]
        axes[1, j].imshow(img, cmap='gray')
        axes[1, j].set_title(f"Axis 1, slice {idx}")
        axes[1, j].axis('off')
    
    # Row 2: slices along axis 2
    for j, idx in enumerate(idx_D):
        img = volume[:, :, idx]
        axes[2, j].imshow(img, cmap='gray')
        axes[2, j].set_title(f"Axis 2, slice {idx}")
        axes[2, j].axis('off')
    
    plt.tight_layout()
    
    # Ensure the output directory exists.
    os.makedirs(save_path, exist_ok=True)
    out_filepath = os.path.join(save_path, filename)
    
    # Save the figure as a PNG file.
    plt.savefig(out_filepath)
    plt.close(fig)
    print(f"Saved volume visualization to {out_filepath}")
