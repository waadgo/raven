# -*- coding: utf-8 -*-
"""
autoencoder_eval_3D_patches_v18_cpuaware_cascade.py

Purpose
-------
RAVEN v18 performs 3D super-resolution inference with the RAVEN autoencoder
using overlap-aware patching and optional cascade upsampling. The main design
goal is to make geometry handling explicit while adding scheduler-aware CPU
threading and RAM-aware automatic batch sizing for cluster jobs.

Axis Convention
---------------
This script uses two different axis conventions on purpose:

1) Image/header geometry uses native SimpleITK index order: `x,y,z`
   - `GetSize()` and `GetSpacing()` are interpreted as `size_xyz` and
     `spacing_xyz`.
   - CLI geometry arguments such as `--scale_xyz` and
     `--target_voxel_size_xyz` always refer to `x,y,z`.
   - This convention is preserved exactly as stored in the input header. The
     script does not canonicalize to RAS.

2) NumPy arrays and patch inference use `z,y,x`
   - `sitk.GetArrayFromImage()` returns arrays in `z,y,x`.
   - Patch shape, stride, overlap, and taper widths are therefore all given as
     `Z,Y,X`.
   - Logs use names like `shape_zyx`, `patch_zyx`, `stride_zyx`, and
     `effective_overlap_zyx` to make that distinction explicit.

If the input orientation is, for example, `LPS`, then:
   - `x` is the right/left axis
   - `y` is the anterior/posterior axis
   - `z` is the inferior/superior axis
The script logs the input orientation code and the anatomical meaning of each
native axis at startup.

Primary Geometry Modes
----------------------
Exactly one of the following geometry specifications is used:

1) `--scale_xyz`
   - Upsampling factor in `x,y,z`
   - One value applies isotropically to all three axes
   - Default: `2,2,2`

2) `--target_voxel_size_xyz`
   - Exact desired output voxel size in millimeters for `x,y,z`
   - One value applies isotropically to all three axes
   - Internally converted to the corresponding scale relative to the input
     spacing

The script resolves one final geometry spec at startup and logs:
   - input `size_xyz`
   - input `spacing_xyz`
   - requested `scale_xyz`
   - requested `target_voxel_size_xyz`
   - resolved output `size_xyz`
   - resolved output `spacing_xyz`

Deprecated Compatibility Flags
------------------------------
The old RAVEN flags are still accepted for compatibility:
   - `--uf_w` -> x scale
   - `--uf_h` -> y scale
   - `--uf_z` -> z scale

These are deprecated and should only be used for older command lines. When any
of them are provided, the script emits a warning and treats them as native
`x,y,z` scale factors.

Patch Inference and Blending
----------------------------
Inference is performed patch-by-patch on the resampled stage input.

Patch-related arguments are all `Z,Y,X`:
   - `--max_patch_size`
   - `--stride`
   - `--target_overlap`
   - `--edge_taper_width`

Stride can be:
   - derived automatically from overlap using
     `--derive_stride_from_overlap` (default), or
   - supplied directly with `--use_manual_stride`

Available blending windows:
   - `triangular`
   - `hann`
   - `flat_taper` (default)

`flat_taper` is designed to preserve a strong center region and only taper the
patch edges. The final merged output is computed voxel-wise as:
   `sum(prediction * weight) / sum(weight)`

Cascade Behavior
----------------
If the requested overall scale is larger than `--cascade_max_step`, the script
splits the resampling into multiple stages. Each stage:
   - resamples the current image to a new `size_xyz` / `spacing_xyz`
   - runs patch inference
   - writes the stage result
   - feeds that result into the next stage

The per-stage log reports:
   - input file
   - output file
   - orientation
   - input `size_xyz` / `spacing_xyz`
   - requested `scale_xyz`
   - requested target voxel size
   - output `size_xyz` / `spacing_xyz`

Intensity Handling
------------------
Important intensity-related options:
   - `--robust_rescale_input`
     clips the initial image to the 0.2 / 99.8 percentiles before inference
   - `--net2out_rescaling`
     controls how the network output in `[-1, 1]` is mapped back before stage
     intensity restoration
   - `--histogram_matching_mode`
     optionally matches the stage output histogram back to the resampled stage
     input
   - `--intensity_range_mode`
     is retained for compatibility with the broader RAVEN model-loading
     workflow

Model and Conditioning Notes
----------------------------
The script loads a RAVEN checkpoint via `--name` and optional `--model_path`.
If the model is a FiLM-conditioned model, the script passes:
   - source spacing in `x,y,z`
   - target spacing in `x,y,z`

This makes the geometry contract explicit for anisotropic inputs.

Defaults in v18
---------------
   - `--scale_xyz 2,2,2`
   - `--batch_size 1` or `--batch_size auto`
   - `--cpu_threads auto`
   - `--num_workers 0` unless explicitly set to `auto` or an integer
   - `--multi_orientation_avg` disabled by default
   - `--histogram_matching_mode masked_nonlinear`
   - `--robust_rescale_input` enabled by default with percentiles 0.2 / 99.8
   - `--window_type flat_taper`
   - `--derive_stride_from_overlap` enabled by default

Execution Examples
------------------
The following are copy-pasteable command examples.

1) Show help from the repository root:
   python inference.py --help

2) Default 2x upsampling in native x,y,z on a de-identified `.mnc`:
   python inference.py --in_name input.mnc --out_name output_raven_v18_x2.mnc --name raven

   For an illustrative input, the geometry calculation could be:
   - input spacing_xyz = (0.9375, 0.9375, 3.0)
   - scale_xyz = (2, 2, 2)
   - output spacing_xyz = (0.46875, 0.46875, 1.5)

3) Request the same geometry explicitly by target voxel size:
   python inference.py --in_name input.mnc --out_name output_raven_v18_vox_0p5_0p5_1p5.mnc --name raven --target_voxel_size_xyz 0.5,0.5,1.5

4) Compatibility mode using deprecated legacy aliases:
   python inference.py --in_name input.mnc --out_name output_raven_v18_legacyuf.mnc --name raven --uf_w 2 --uf_h 2 --uf_z 2

5) NIfTI example with explicit target voxel size and multi-orientation averaging enabled:
   python inference.py --in_name input.nii.gz --out_name output_raven_v18.nii.gz --name raven --target_voxel_size_xyz 0.5,0.5,1.0 --multi_orientation_avg

Output Naming
-------------
If `--iname_new` is not supplied, v18 auto-generates a preprocessing sidecar
name using explicit geometry text instead of the older `_UF...` pattern, for
example:
   - `_preprocessed_scale_x2_y2_z2`
   - `_preprocessed_vox_0.46875x0.46875x1.5mm_xyz`
"""

import os
import sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# The latest container image bundled this entry point together with a newer
# inference-only ``taming`` implementation.  Add that vendored support tree
# before importing model modules so a root-level ``python inference.py`` uses
# precisely the v1.3 inference runtime, rather than the historical training
# modules at the repository root.
# DEBUG CHECK: this directory must exist in a complete source checkout; the
# error below otherwise explains why the model imports cannot be trusted.
_SCRIPT_DIRECTORY = os.path.abspath(os.path.dirname(__file__))
_INFERENCE_RUNTIME_DIRECTORY = os.path.join(_SCRIPT_DIRECTORY, "inference_runtime")
if not os.path.isdir(_INFERENCE_RUNTIME_DIRECTORY):
    raise RuntimeError(
        "RAVEN inference support files are missing. Expected directory: "
        f"{_INFERENCE_RUNTIME_DIRECTORY}"
    )
if _INFERENCE_RUNTIME_DIRECTORY not in sys.path:
    sys.path.insert(0, _INFERENCE_RUNTIME_DIRECTORY)


def _early_positive_int(raw_value):
    try:
        value = int(str(raw_value).strip())
    except Exception:
        return None
    return value if value > 0 else None


def _early_cpu_count_from_affinity():
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return None


def _early_cpu_threads_from_argv():
    argv = list(sys.argv[1:])
    for index, item in enumerate(argv):
        if item == "--cpu_threads" and index + 1 < len(argv):
            value = argv[index + 1]
        elif item.startswith("--cpu_threads="):
            value = item.split("=", 1)[1]
        else:
            continue
        if str(value).strip().lower() == "auto":
            break
        parsed = _early_positive_int(value)
        if parsed:
            return parsed
        break
    return None


def _early_detect_cpu_threads():
    for candidate in (
        _early_cpu_threads_from_argv(),
        _early_positive_int(os.environ.get("RAVEN_CPU_THREADS")),
        _early_positive_int(os.environ.get("SLURM_CPUS_PER_TASK")),
        _early_cpu_count_from_affinity(),
        os.cpu_count(),
    ):
        if candidate and candidate > 0:
            return int(candidate)
    return 1


_PREIMPORT_CPU_THREADS = _early_detect_cpu_threads()
for _thread_env_name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    os.environ.setdefault(_thread_env_name, str(_PREIMPORT_CPU_THREADS))

import argparse
import gc
import inspect
import logging
import math
import resource
import time
from itertools import zip_longest
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# --- Dependency Imports ---
try:
    from omegaconf import OmegaConf
except ImportError:
    print("ERROR: OmegaConf not found. Please install it: pip install omegaconf")
    sys.exit(1)

try:
    from taming.models.autoencoders import AutoencoderKL3D, AutoencoderKL3DFiLM_BiCond, VQModel3D
except ImportError as e:
    print(
        f"ERROR: Could not import Taming 3D models: {e}\n"
        "Please ensure the 'taming-transformers-rom1504' or equivalent library is installed."
    )
    sys.exit(1)

try:
    from data_loader.load_neuroimaging_data_final import OrigDataThickPatches
    from utils_v2 import model_loading_wizard_ae_v2
except ImportError as e:
    print(
        f"ERROR: Missing local modules: {e}\n"
        "Ensure 'data_loader/load_neuroimaging_data_final.py' and 'utils_v2.py' are on the PYTHONPATH."
    )
    sys.exit(1)


# ---------------------------- Logging ----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", stream=sys.stdout)
logger = logging.getLogger("eval_ae_3d_v17_cascade")

HELPTEXT = (__doc__ or "").strip()

DEFAULT_SCALE_XYZ = (2.0, 2.0, 2.0)


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


class _StoreValueAndFlag(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"{self.dest}_specified", True)


# ---------------------------- Utilities ----------------------------
def _parse_triplet_int(raw_value, arg_name, axis_label="Z,Y,X"):
    if isinstance(raw_value, (tuple, list)):
        if len(raw_value) != 3:
            raise ValueError(f"{arg_name} must have 3 values ({axis_label}), got {raw_value}")
        return tuple(int(v) for v in raw_value)

    parts = [p.strip() for p in str(raw_value).split(",") if p.strip()]
    if len(parts) == 1:
        value = int(parts[0])
        return (value, value, value)
    if len(parts) == 3:
        return tuple(int(v) for v in parts)
    raise ValueError(
        f"{arg_name} must be one int or three comma-separated ints ({axis_label}), got '{raw_value}'"
    )


def _parse_triplet_float(raw_value, arg_name, axis_label="x,y,z"):
    if isinstance(raw_value, (tuple, list)):
        if len(raw_value) != 3:
            raise ValueError(f"{arg_name} must have 3 values ({axis_label}), got {raw_value}")
        return tuple(float(v) for v in raw_value)

    parts = [p.strip() for p in str(raw_value).split(",") if p.strip()]
    if len(parts) == 1:
        value = float(parts[0])
        return (value, value, value)
    if len(parts) == 3:
        return tuple(float(v) for v in parts)
    raise ValueError(
        f"{arg_name} must be one value or three comma-separated values ({axis_label}), got '{raw_value}'"
    )


def _parse_auto_or_positive_int(raw_value, arg_name):
    if str(raw_value).strip().lower() == "auto":
        return "auto"
    try:
        value = int(str(raw_value).strip())
    except Exception as exc:
        raise ValueError(f"{arg_name} must be 'auto' or a positive integer, got '{raw_value}'") from exc
    if value <= 0:
        raise ValueError(f"{arg_name} must be 'auto' or a positive integer, got '{raw_value}'")
    return value


def _parse_auto_or_nonnegative_int(raw_value, arg_name):
    if str(raw_value).strip().lower() == "auto":
        return "auto"
    try:
        value = int(str(raw_value).strip())
    except Exception as exc:
        raise ValueError(f"{arg_name} must be 'auto' or a non-negative integer, got '{raw_value}'") from exc
    if value < 0:
        raise ValueError(f"{arg_name} must be 'auto' or a non-negative integer, got '{raw_value}'")
    return value


def _positive_int_from_env(name):
    return _early_positive_int(os.environ.get(name))


def _detect_cpu_budget():
    candidates = [
        ("--cpu_threads", None),
        ("RAVEN_CPU_THREADS", _positive_int_from_env("RAVEN_CPU_THREADS")),
        ("SLURM_CPUS_PER_TASK", _positive_int_from_env("SLURM_CPUS_PER_TASK")),
        ("cpu_affinity", _early_cpu_count_from_affinity()),
        ("os.cpu_count", os.cpu_count()),
    ]
    for source, value in candidates:
        if value and int(value) > 0:
            return int(value), source
    return 1, "fallback"


def _parse_slurm_memory_mb(raw_value):
    value = _early_positive_int(raw_value)
    return value * 1024 * 1024 if value else None


def _read_first_int_file(path):
    try:
        raw_value = Path(path).read_text(encoding="utf-8").strip()
    except Exception:
        return None
    if raw_value.lower() == "max":
        return None
    value = _early_positive_int(raw_value)
    return value


def _detect_cgroup_memory_limit_bytes():
    cgroup_v2_limit = _read_first_int_file("/sys/fs/cgroup/memory.max")
    if cgroup_v2_limit and cgroup_v2_limit < (1 << 60):
        return cgroup_v2_limit
    cgroup_v1_limit = _read_first_int_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if cgroup_v1_limit and cgroup_v1_limit < (1 << 60):
        return cgroup_v1_limit
    return None


def _detect_proc_memavailable_bytes():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:
        return None
    return None


def _current_rss_bytes():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:
        pass
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


def _peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes; macOS reports bytes. This container runs Linux,
    # but keep the guard so the function is harmless elsewhere.
    return int(peak if peak > 10**10 else peak * 1024)


def _detect_memory_budget_bytes():
    slurm_node = _parse_slurm_memory_mb(os.environ.get("SLURM_MEM_PER_NODE"))
    if slurm_node:
        return slurm_node, "SLURM_MEM_PER_NODE"

    slurm_per_cpu = _parse_slurm_memory_mb(os.environ.get("SLURM_MEM_PER_CPU"))
    slurm_cpus = _positive_int_from_env("SLURM_CPUS_PER_TASK")
    if slurm_per_cpu and slurm_cpus:
        return slurm_per_cpu * slurm_cpus, "SLURM_MEM_PER_CPU*SLURM_CPUS_PER_TASK"

    slurm_gpu = _parse_slurm_memory_mb(os.environ.get("SLURM_MEM_PER_GPU"))
    if slurm_gpu:
        return slurm_gpu, "SLURM_MEM_PER_GPU"

    cgroup_limit = _detect_cgroup_memory_limit_bytes()
    if cgroup_limit:
        return cgroup_limit, "cgroup"

    mem_available = _detect_proc_memavailable_bytes()
    if mem_available:
        return _current_rss_bytes() + mem_available, "/proc/meminfo MemAvailable"

    return None, "unknown"


def _format_bytes(num_bytes):
    if num_bytes is None:
        return "unknown"
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _resolve_runtime_resources(args):
    if args.cpu_threads == "auto":
        cpu_threads, cpu_source = _detect_cpu_budget()
    else:
        cpu_threads, cpu_source = int(args.cpu_threads), "--cpu_threads"

    if args.num_workers == "auto":
        num_workers = min(4, max(0, cpu_threads // 8)) if args.device.type == "cpu" else 0
        num_workers_source = "auto"
    else:
        num_workers = int(args.num_workers)
        num_workers_source = "--num_workers"

    if args.cpu_interop_threads == "auto":
        cpu_interop_threads = min(4, max(1, cpu_threads // 4))
        cpu_interop_source = "auto"
    else:
        cpu_interop_threads = int(args.cpu_interop_threads)
        cpu_interop_source = "--cpu_interop_threads"

    torch_threads = max(1, cpu_threads - num_workers)
    for env_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
    ):
        os.environ[env_name] = str(torch_threads)

    try:
        torch.set_num_threads(torch_threads)
    except Exception as exc:
        logger.warning(f"Could not set torch intra-op threads to {torch_threads}: {exc}")
    try:
        torch.set_num_interop_threads(cpu_interop_threads)
    except Exception as exc:
        logger.warning(f"Could not set torch inter-op threads to {cpu_interop_threads}: {exc}")
    try:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(torch_threads)
    except Exception as exc:
        logger.warning(f"Could not set SimpleITK global threads to {torch_threads}: {exc}")

    args.cpu_threads_resolved = cpu_threads
    args.cpu_threads_source = cpu_source
    args.torch_threads_resolved = torch_threads
    args.cpu_interop_threads_resolved = cpu_interop_threads
    args.cpu_interop_threads_source = cpu_interop_source
    args.num_workers_resolved = num_workers
    args.num_workers_source = num_workers_source
    args.memory_budget_bytes, args.memory_budget_source = _detect_memory_budget_bytes()

    logger.info("Runtime resource summary:")
    logger.info(f"  device={args.device}")
    logger.info(f"  cpu_budget={cpu_threads} source={cpu_source}")
    logger.info(f"  torch_num_threads={torch.get_num_threads()}")
    logger.info(f"  torch_num_interop_threads={torch.get_num_interop_threads()}")
    logger.info(f"  simpleitk_threads={sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()}")
    logger.info(f"  dataloader_workers={num_workers} source={num_workers_source}")
    logger.info(f"  dataloader_prefetch_factor={args.prefetch_factor if num_workers > 0 else 'disabled'}")
    logger.info(f"  memory_budget={_format_bytes(args.memory_budget_bytes)} source={args.memory_budget_source}")
    logger.info(f"  max_ram_fraction={args.max_ram_fraction:.3f}")
    return args


def _dataloader_worker_init(worker_id):
    worker_threads = max(1, int(os.environ.get("RAVEN_CPU_WORKER_THREADS", "1")))
    for env_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
    ):
        os.environ[env_name] = str(worker_threads)
    try:
        torch.set_num_threads(worker_threads)
    except Exception:
        pass
    try:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(worker_threads)
    except Exception:
        pass


def _format_scalar(value, digits=6):
    value = float(value)
    if abs(value - round(value)) < 1e-8:
        return str(int(round(value)))
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _format_triplet(values, digits=6):
    return "(" + ", ".join(_format_scalar(v, digits=digits) for v in values) + ")"


def _compute_effective_overlap(patch_shape_zyx, stride_zyx):
    return tuple(max(0, int(p) - int(s)) for p, s in zip(patch_shape_zyx, stride_zyx))


def _build_flat_taper_1d(dim_size, taper_width, edge_min_weight):
    if dim_size <= 1:
        return torch.ones(dim_size, dtype=torch.float32)

    taper = int(max(0, min(int(taper_width), (dim_size - 1) // 2)))
    if taper == 0:
        return torch.ones(dim_size, dtype=torch.float32)

    x = torch.linspace(1.0 / (taper + 1), taper / (taper + 1), steps=taper, dtype=torch.float32)
    ramp = edge_min_weight + (1.0 - edge_min_weight) * 0.5 * (1.0 - torch.cos(math.pi * x))
    weights = torch.ones(dim_size, dtype=torch.float32)
    weights[:taper] = ramp
    weights[-taper:] = torch.flip(ramp, dims=[0])
    return weights


def get_window_weights(
    patch_shape_zyx,
    window_type="flat_taper",
    edge_taper_width_zyx=(15, 15, 15),
    edge_min_weight=0.05,
):
    if not isinstance(patch_shape_zyx, (tuple, list)) or len(patch_shape_zyx) != 3:
        raise ValueError(f"patch_shape_zyx must be (Z,Y,X), got {patch_shape_zyx}")
    if window_type not in ["triangular", "hann", "flat_taper"]:
        raise ValueError(f"Unsupported window_type '{window_type}'.")

    edge_min_weight = float(edge_min_weight)
    if not (0.0 < edge_min_weight <= 1.0):
        raise ValueError(f"edge_min_weight must be in (0,1], got {edge_min_weight}")

    if edge_taper_width_zyx is None:
        edge_taper_width_zyx = (0, 0, 0)
    if isinstance(edge_taper_width_zyx, int):
        edge_taper_width_zyx = (edge_taper_width_zyx, edge_taper_width_zyx, edge_taper_width_zyx)

    weights_1d = []
    for dim_size, taper in zip(patch_shape_zyx, edge_taper_width_zyx):
        if dim_size <= 1:
            weights = torch.ones(dim_size, dtype=torch.float32)
        elif window_type == "triangular":
            coords = torch.arange(dim_size, dtype=torch.float32)
            center = (dim_size - 1.0) / 2.0
            dist = torch.abs(coords - center)
            half = dim_size / 2.0
            weights = torch.clamp(1.0 - dist / half, min=0.0)
        elif window_type == "hann":
            coords = torch.arange(dim_size, dtype=torch.float32)
            weights = 0.5 * (1.0 - torch.cos(2.0 * math.pi * coords / (dim_size - 1.0)))
        else:
            weights = _build_flat_taper_1d(dim_size, taper, edge_min_weight)
        weights_1d.append(weights)

    weights_3d = (
        weights_1d[0][:, None, None] *
        weights_1d[1][None, :, None] *
        weights_1d[2][None, None, :]
    )
    max_weight = torch.max(weights_3d)
    return weights_3d / max_weight if float(max_weight) > 1e-8 else weights_3d


def _compute_cascade_schedule(total_scale_xyz, max_step):
    def steps_for_axis(scale_factor, axis_max_step):
        scale_factor = float(scale_factor)
        if scale_factor <= 0.0:
            raise ValueError(f"Scale factors must be > 0, got {scale_factor}")
        if abs(scale_factor - 1.0) <= 1e-8:
            return [1.0]
        if scale_factor < 1.0:
            return [scale_factor]

        steps = []
        remaining = scale_factor
        while remaining > axis_max_step * (1.0 + 1e-8):
            steps.append(axis_max_step)
            remaining /= axis_max_step
        steps.append(remaining)
        return steps

    steps_x = steps_for_axis(total_scale_xyz[0], max_step)
    steps_y = steps_for_axis(total_scale_xyz[1], max_step)
    steps_z = steps_for_axis(total_scale_xyz[2], max_step)
    return [
        (float(scale_x), float(scale_y), float(scale_z))
        for scale_x, scale_y, scale_z in zip_longest(steps_x, steps_y, steps_z, fillvalue=1.0)
    ]


def _resample_sitk_image(img, scale_xyz, order):
    current_spacing_xyz = np.array(list(img.GetSpacing()), dtype=float)
    new_spacing_xyz = current_spacing_xyz / np.array(scale_xyz, dtype=float)
    current_size_xyz = np.array(list(img.GetSize()), dtype=float)
    new_size_xyz = tuple(max(1, int(round(size * scale))) for size, scale in zip(current_size_xyz, scale_xyz))
    interp_map = {0: sitk.sitkNearestNeighbor, 1: sitk.sitkLinear, 3: sitk.sitkBSpline}
    return sitk.Resample(
        img,
        new_size_xyz,
        sitk.Transform(),
        interp_map.get(order, sitk.sitkLinear),
        img.GetOrigin(),
        tuple(new_spacing_xyz.tolist()),
        img.GetDirection(),
        0,
        img.GetPixelID(),
    )


def _split_stem_and_ext(path_obj):
    name = path_obj.name
    lower_name = name.lower()
    if lower_name.endswith(".nii.gz"):
        return name[:-7], name[-7:]
    return path_obj.stem, path_obj.suffix


def _get_orientation_code(direction):
    try:
        return sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(direction)
    except Exception:
        return "UNKNOWN"


def _orientation_axis_description(letter):
    mapping = {
        "L": ("R<->L", "L"),
        "R": ("R<->L", "R"),
        "P": ("A<->P", "P"),
        "A": ("A<->P", "A"),
        "S": ("I<->S", "S"),
        "I": ("I<->S", "I"),
    }
    return mapping.get(letter, ("unknown", "?"))


def _log_orientation_summary(orientation_code):
    logger.info(f"  orientation={orientation_code}")
    if len(orientation_code) != 3:
        logger.info("  x=unknown")
        logger.info("  y=unknown")
        logger.info("  z=unknown")
        return

    for axis_name, letter in zip(("x", "y", "z"), orientation_code):
        pair_label, positive_letter = _orientation_axis_description(letter)
        logger.info(f"  {axis_name}={pair_label} (positive->{positive_letter})")


def _resolve_geometry_spec(args, img):
    args.input_size_xyz = tuple(int(v) for v in img.GetSize())
    args.input_spacing_xyz = tuple(float(v) for v in img.GetSpacing())

    if args.geometry_mode == "target_voxel_size_xyz":
        args.requested_target_voxel_size_xyz = tuple(float(v) for v in args.target_voxel_size_xyz)
        args.requested_scale_xyz = tuple(
            input_spacing / target_spacing
            for input_spacing, target_spacing in zip(args.input_spacing_xyz, args.requested_target_voxel_size_xyz)
        )
    else:
        args.requested_scale_xyz = tuple(float(v) for v in args.scale_xyz)
        args.requested_target_voxel_size_xyz = tuple(
            input_spacing / scale
            for input_spacing, scale in zip(args.input_spacing_xyz, args.requested_scale_xyz)
        )

    args.resolved_output_size_xyz = tuple(
        max(1, int(round(input_size * scale)))
        for input_size, scale in zip(args.input_size_xyz, args.requested_scale_xyz)
    )
    args.resolved_scale_xyz = tuple(
        output_size / input_size
        for output_size, input_size in zip(args.resolved_output_size_xyz, args.input_size_xyz)
    )
    args.resolved_target_voxel_size_xyz = tuple(
        input_spacing / scale
        for input_spacing, scale in zip(args.input_spacing_xyz, args.resolved_scale_xyz)
    )

    # Preserve compatibility semantics for any downstream helper that still looks at uf_*.
    args.uf_w = args.resolved_scale_xyz[0]
    args.uf_h = args.resolved_scale_xyz[1]
    args.uf_z = args.resolved_scale_xyz[2]
    return args


def _geometry_suffix(args):
    if args.geometry_mode == "target_voxel_size_xyz":
        return (
            "vox_"
            + "x".join(_format_scalar(v, digits=6) for v in args.requested_target_voxel_size_xyz)
            + "mm_xyz"
        )
    return (
        f"scale_x{_format_scalar(args.requested_scale_xyz[0])}"
        f"_y{_format_scalar(args.requested_scale_xyz[1])}"
        f"_z{_format_scalar(args.requested_scale_xyz[2])}"
    )


def _otsu_foreground_mask_np(reference_image_sitk):
    mask_img = sitk.OtsuThreshold(sitk.Cast(reference_image_sitk, sitk.sitkFloat32), 0, 1, 128)
    return sitk.GetArrayFromImage(mask_img).astype(bool)


def _cdf_match_values(source_values, reference_values):
    source_values = np.asarray(source_values, dtype=np.float32).ravel()
    reference_values = np.asarray(reference_values, dtype=np.float32).ravel()
    if source_values.size == 0 or reference_values.size == 0:
        raise ValueError("Source and reference values for histogram matching must be non-empty.")

    src_unique, src_inverse, src_counts = np.unique(
        source_values,
        return_inverse=True,
        return_counts=True,
    )
    ref_unique, ref_counts = np.unique(reference_values, return_counts=True)
    if src_unique.size < 2 or ref_unique.size < 2:
        raise ValueError("Source and reference values must each contain at least two unique intensities.")

    src_quantiles = np.cumsum(src_counts, dtype=np.float64)
    src_quantiles /= src_quantiles[-1]
    ref_quantiles = np.cumsum(ref_counts, dtype=np.float64)
    ref_quantiles /= ref_quantiles[-1]

    matched_unique = np.interp(src_quantiles, ref_quantiles, ref_unique)
    return matched_unique[src_inverse].astype(np.float32, copy=False)


def _apply_linear_match_np(source_np, reference_np, mask_np=None):
    output_np = source_np.astype(np.float32, copy=True)
    source_values = source_np[mask_np] if mask_np is not None else source_np
    reference_values = reference_np[mask_np] if mask_np is not None else reference_np

    mean_src = float(np.mean(source_values))
    std_src = float(np.std(source_values))
    mean_ref = float(np.mean(reference_values))
    std_ref = float(np.std(reference_values))

    scale = std_ref / (std_src if std_src > 1e-8 else 1e-8)
    matched_values = (source_values.astype(np.float32) - mean_src) * scale + mean_ref
    if mask_np is None:
        output_np = matched_values.astype(np.float32, copy=False)
    else:
        output_np[mask_np] = matched_values.astype(np.float32, copy=False)
    return output_np


def _apply_masked_nonlinear_match_np(source_np, reference_np, mask_np):
    output_np = source_np.astype(np.float32, copy=True)
    output_np[mask_np] = _cdf_match_values(source_np[mask_np], reference_np[mask_np])
    return output_np


def _apply_histogram_matching(stage_output_sitk, stage_input_resampled, args, stage_label=None):
    mode = str(args.histogram_matching_mode)
    if mode == "none":
        return stage_output_sitk

    stage_desc = f"stage {stage_label}" if stage_label else "stage"
    source_float = sitk.Cast(stage_output_sitk, sitk.sitkFloat32)
    reference_float = sitk.Cast(stage_input_resampled, sitk.sitkFloat32)

    bare_mode = mode
    mask_np = None
    if mode.startswith("masked_"):
        bare_mode = mode.replace("masked_", "", 1)
        try:
            mask_np = _otsu_foreground_mask_np(reference_float)
        except Exception as exc:
            logger.warning(f"{stage_desc} Otsu mask generation failed; skipping histogram matching: {exc}")
            return stage_output_sitk

        mask_voxels = int(mask_np.sum())
        total_voxels = int(mask_np.size)
        logger.info(
            f"{stage_desc} Otsu foreground voxels={mask_voxels}/{total_voxels}"
        )
        if mask_voxels == 0 or mask_voxels == total_voxels:
            logger.warning(
                f"{stage_desc} Otsu mask is empty or degenerate; skipping histogram matching."
            )
            return stage_output_sitk

    try:
        if bare_mode == "nonlinear" and mask_np is None:
            matcher = sitk.HistogramMatchingImageFilter()
            matcher.SetNumberOfHistogramLevels(1024)
            matcher.SetNumberOfMatchPoints(7)
            matcher.ThresholdAtMeanIntensityOn()
            matched_float = matcher.Execute(source_float, reference_float)
            return sitk.Cast(matched_float, stage_output_sitk.GetPixelID())

        source_np = sitk.GetArrayFromImage(source_float).astype(np.float32, copy=False)
        reference_np = sitk.GetArrayFromImage(reference_float).astype(np.float32, copy=False)

        if bare_mode == "nonlinear":
            matched_np = _apply_masked_nonlinear_match_np(source_np, reference_np, mask_np)
        elif bare_mode == "linear":
            matched_np = _apply_linear_match_np(source_np, reference_np, mask_np)
        else:
            raise ValueError(f"Unsupported histogram matching mode: {mode}")

        matched_img = sitk.GetImageFromArray(matched_np.astype(np.float32, copy=False))
        matched_img.CopyInformation(stage_output_sitk)
        return sitk.Cast(matched_img, stage_output_sitk.GetPixelID())
    except Exception as exc:
        logger.warning(f"Histogram matching for {stage_desc} failed: {exc}")
        return stage_output_sitk


# ---------------------------- Arg Parsing ----------------------------
def options_parse():
    parser = argparse.ArgumentParser(
        description=HELPTEXT,
        formatter_class=_HelpFormatter,
    )
    parser.set_defaults(
        scale_xyz_specified=False,
        target_voxel_size_xyz_specified=False,
        uf_w_specified=False,
        uf_h_specified=False,
        uf_z_specified=False,
    )

    parser.add_argument("--in_name", type=str, required=True, help="Path to input 3D volume.")
    parser.add_argument(
        "--out_name",
        type=str,
        required=True,
        help="Path for the final output file (or base directory name if saving intermediates).",
    )
    parser.add_argument(
        "--iname_new",
        type=str,
        default=None,
        help="Optional path for an auto-named preprocessed input sidecar.",
    )
    parser.add_argument("--skip_existing", action="store_true", default=False, help="Skip if final output already exists.")
    parser.add_argument(
        "--save_intermediate_stages",
        action="store_true",
        default=False,
        help="If set, save all intermediate cascade files in a structured output folder.",
    )

    geometry_group = parser.add_mutually_exclusive_group()
    geometry_group.add_argument(
        "--scale_xyz",
        action=_StoreValueAndFlag,
        default="2,2,2",
        help="Upsampling scale in x,y,z. One value applies to all axes. Default: 2,2,2.",
    )
    geometry_group.add_argument(
        "--target_voxel_size_xyz",
        action=_StoreValueAndFlag,
        default=None,
        help="Exact target voxel size in mm for x,y,z. One value applies to all axes.",
    )

    parser.add_argument(
        "--uf_w",
        action=_StoreValueAndFlag,
        type=float,
        default=None,
        help="DEPRECATED: alias for x scale.",
    )
    parser.add_argument(
        "--uf_h",
        action=_StoreValueAndFlag,
        type=float,
        default=None,
        help="DEPRECATED: alias for y scale.",
    )
    parser.add_argument(
        "--uf_z",
        action=_StoreValueAndFlag,
        type=float,
        default=None,
        help="DEPRECATED: alias for z scale.",
    )

    parser.add_argument("--order", type=int, default=1, help="Resample interpolation: 0=Nearest, 1=Linear, 3=BSpline.")
    robust_group = parser.add_mutually_exclusive_group()
    robust_group.add_argument(
        "--robust_rescale_input",
        dest="robust_rescale_input",
        action="store_true",
        help="Enable percentile clipping of the initial image before inference.",
    )
    robust_group.add_argument(
        "--no_robust_rescale_input",
        dest="robust_rescale_input",
        action="store_false",
        help="Disable percentile clipping of the initial image before inference.",
    )
    parser.set_defaults(robust_rescale_input=True)
    parser.add_argument(
        "--robust_rescale_low_percentile",
        type=float,
        default=0.2,
        help="Lower percentile for robust input clipping.",
    )
    parser.add_argument(
        "--robust_rescale_high_percentile",
        type=float,
        default=99.8,
        help="Upper percentile for robust input clipping.",
    )
    parser.add_argument("--use_scipy", action="store_true", default=False, help="(Compatibility) Dummy argument.")
    parser.add_argument("--cascade_max_step", type=float, default=2.0)
    cascade_group = parser.add_mutually_exclusive_group()
    cascade_group.add_argument("--enable_cascade", dest="enable_cascade", action="store_true")
    cascade_group.add_argument("--disable_cascade", dest="enable_cascade", action="store_false")
    parser.set_defaults(enable_cascade=True)

    parser.add_argument("--intensity_range_mode", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--net2out_rescaling", default="clamp", choices=["clamp", "linear"])
    parser.add_argument(
        "--histogram_matching_mode",
        type=str,
        default="masked_nonlinear",
        choices=["masked_nonlinear", "masked_linear", "nonlinear", "linear", "none"],
    )
    parser.add_argument("--name", type=str, required=True, help="Model identifier for loading.")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--use_amp", action="store_true", default=False)
    parser.add_argument("--no_cuda", action="store_true", default=False)
    parser.add_argument("--batch_size", type=str, default="1", help="Number of patches per forward pass, or 'auto'.")
    parser.add_argument("--cpu_threads", type=str, default="auto", help="CPU thread budget, or 'auto'.")
    parser.add_argument("--cpu_interop_threads", type=str, default="auto", help="PyTorch CPU inter-op threads, or 'auto'.")
    parser.add_argument("--num_workers", type=str, default="0", help="DataLoader worker count, or 'auto'.")
    parser.add_argument("--cpu_worker_threads", type=int, default=1, help="Thread count inside each DataLoader worker.")
    parser.add_argument("--prefetch_factor", type=int, default=2, help="DataLoader prefetch factor when workers > 0.")
    parser.add_argument("--max_ram_fraction", type=float, default=0.75, help="Fraction of detected RAM budget usable by this process.")
    parser.add_argument("--batch_autotune_max", type=int, default=64, help="Upper bound for automatic batch size.")
    parser.add_argument(
        "--batch_autotune_warmup_patches",
        type=int,
        default=2,
        help="Number of representative patches used for batch-size probing.",
    )

    parser.add_argument("--max_patch_size", type=str, default="160,32,160", help="Patch size as Z,Y,X.")
    parser.add_argument("--stride", type=str, default="80,16,80", help="Manual stride as Z,Y,X (used when --use_manual_stride).")
    parser.add_argument(
        "--target_overlap",
        type=str,
        default="15,15,15",
        help="Target overlap in voxels as Z,Y,X. Used when deriving stride.",
    )
    stride_group = parser.add_mutually_exclusive_group()
    stride_group.add_argument(
        "--derive_stride_from_overlap",
        dest="derive_stride_from_overlap",
        action="store_true",
        help="Derive stride as patch_size - target_overlap.",
    )
    stride_group.add_argument(
        "--use_manual_stride",
        dest="derive_stride_from_overlap",
        action="store_false",
        help="Use --stride directly.",
    )
    parser.set_defaults(derive_stride_from_overlap=True)

    parser.add_argument("--merging_method", type=str, default="soft", choices=["average", "soft"])
    parser.add_argument("--window_type", type=str, default="flat_taper", choices=["triangular", "hann", "flat_taper"])
    parser.add_argument(
        "--edge_taper_width",
        type=str,
        default="auto",
        help="For flat_taper only. One int or Z,Y,X. 'auto' uses effective overlap per axis.",
    )
    parser.add_argument(
        "--edge_min_weight",
        type=float,
        default=0.05,
        help="Minimum relative weight at patch edges for flat_taper, in (0,1].",
    )

    multi_orientation_group = parser.add_mutually_exclusive_group()
    multi_orientation_group.add_argument(
        "--multi_orientation_avg",
        dest="multi_orientation_avg",
        action="store_true",
        help="Enable averaging across three array-axis permutations.",
    )
    multi_orientation_group.add_argument(
        "--no_multi_orientation_avg",
        dest="multi_orientation_avg",
        action="store_false",
        help="Disable multi-orientation averaging. Default: disabled.",
    )
    parser.set_defaults(multi_orientation_avg=False)

    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--proc_time_txt", type=str, default=None)

    args = parser.parse_args()

    try:
        args.max_patch_size_zyx = _parse_triplet_int(args.max_patch_size, "--max_patch_size", axis_label="Z,Y,X")
        args.stride_zyx = _parse_triplet_int(args.stride, "--stride", axis_label="Z,Y,X")
        args.target_overlap_zyx = _parse_triplet_int(args.target_overlap, "--target_overlap", axis_label="Z,Y,X")
        args.scale_xyz = _parse_triplet_float(args.scale_xyz, "--scale_xyz", axis_label="x,y,z")
        args.batch_size_requested = _parse_auto_or_positive_int(args.batch_size, "--batch_size")
        args.cpu_threads = _parse_auto_or_positive_int(args.cpu_threads, "--cpu_threads")
        args.cpu_interop_threads = _parse_auto_or_positive_int(args.cpu_interop_threads, "--cpu_interop_threads")
        args.num_workers = _parse_auto_or_nonnegative_int(args.num_workers, "--num_workers")
        if args.target_voxel_size_xyz is not None:
            args.target_voxel_size_xyz = _parse_triplet_float(
                args.target_voxel_size_xyz,
                "--target_voxel_size_xyz",
                axis_label="x,y,z",
            )
    except Exception as exc:
        parser.error(str(exc))

    if any(v <= 0 for v in args.max_patch_size_zyx):
        parser.error("--max_patch_size values must all be > 0.")
    if any(v <= 0 for v in args.stride_zyx):
        parser.error("--stride values must all be > 0.")
    if any(v < 0 for v in args.target_overlap_zyx):
        parser.error("--target_overlap values must all be >= 0.")
    if any(v <= 0 for v in args.scale_xyz):
        parser.error("--scale_xyz values must all be > 0.")
    if args.cpu_worker_threads <= 0:
        parser.error("--cpu_worker_threads must be > 0.")
    if args.prefetch_factor <= 0:
        parser.error("--prefetch_factor must be > 0.")
    if not (0.0 < float(args.max_ram_fraction) < 1.0):
        parser.error("--max_ram_fraction must be in (0,1).")
    if args.batch_autotune_max <= 0:
        parser.error("--batch_autotune_max must be > 0.")
    if args.batch_autotune_warmup_patches <= 0:
        parser.error("--batch_autotune_warmup_patches must be > 0.")
    if args.target_voxel_size_xyz is not None and any(v <= 0 for v in args.target_voxel_size_xyz):
        parser.error("--target_voxel_size_xyz values must all be > 0.")
    if not (0.0 < float(args.edge_min_weight) <= 1.0):
        parser.error("--edge_min_weight must be in (0,1].")
    if not (0.0 <= float(args.robust_rescale_low_percentile) < float(args.robust_rescale_high_percentile) <= 100.0):
        parser.error("--robust_rescale_low_percentile and --robust_rescale_high_percentile must satisfy 0 <= low < high <= 100.")

    args.deprecated_uf_aliases_used = args.uf_w_specified or args.uf_h_specified or args.uf_z_specified
    if args.deprecated_uf_aliases_used and (args.scale_xyz_specified or args.target_voxel_size_xyz_specified):
        parser.error("Do not mix deprecated --uf_* flags with --scale_xyz or --target_voxel_size_xyz.")

    if args.deprecated_uf_aliases_used:
        args.geometry_mode = "scale_xyz"
        args.scale_xyz = (
            float(args.uf_w) if args.uf_w is not None else 1.0,
            float(args.uf_h) if args.uf_h is not None else 1.0,
            float(args.uf_z) if args.uf_z is not None else 1.0,
        )
        if any(v <= 0 for v in args.scale_xyz):
            parser.error("Deprecated --uf_w/--uf_h/--uf_z values must all be > 0.")
        logger.warning(
            "Deprecated geometry flags used: --uf_w/--uf_h/--uf_z map to x/y/z. Prefer --scale_xyz."
        )
    elif args.target_voxel_size_xyz_specified:
        args.geometry_mode = "target_voxel_size_xyz"
    else:
        args.geometry_mode = "scale_xyz"

    if args.derive_stride_from_overlap:
        clamped_overlap_zyx = tuple(
            min(int(overlap), int(patch) - 1) if int(patch) > 1 else 0
            for overlap, patch in zip(args.target_overlap_zyx, args.max_patch_size_zyx)
        )
        if clamped_overlap_zyx != args.target_overlap_zyx:
            logger.warning(
                f"Clamped target_overlap_zyx from {args.target_overlap_zyx} to {clamped_overlap_zyx} to keep stride >= 1."
            )
        args.target_overlap_zyx = clamped_overlap_zyx
        args.stride_zyx = tuple(
            max(1, int(patch) - int(overlap))
            for patch, overlap in zip(args.max_patch_size_zyx, args.target_overlap_zyx)
        )
    else:
        if any(stride > patch for stride, patch in zip(args.stride_zyx, args.max_patch_size_zyx)):
            parser.error("--stride cannot exceed --max_patch_size (would create uncovered gaps).")

    args.effective_overlap_zyx = _compute_effective_overlap(args.max_patch_size_zyx, args.stride_zyx)

    if str(args.edge_taper_width).lower() == "auto":
        args.edge_taper_width_zyx = args.effective_overlap_zyx
    else:
        try:
            args.edge_taper_width_zyx = _parse_triplet_int(args.edge_taper_width, "--edge_taper_width", axis_label="Z,Y,X")
        except Exception as exc:
            parser.error(str(exc))

    if any(v < 0 for v in args.edge_taper_width_zyx):
        parser.error("--edge_taper_width values must be >= 0.")

    args.edge_taper_width_zyx = tuple(
        min(int(taper), (int(patch) - 1) // 2 if int(patch) > 1 else 0)
        for taper, patch in zip(args.edge_taper_width_zyx, args.max_patch_size_zyx)
    )

    logger.info(
        f"Patches patch_zyx={args.max_patch_size_zyx} "
        f"stride_zyx={args.stride_zyx} "
        f"effective_overlap_zyx={args.effective_overlap_zyx} "
        f"window={args.window_type} taper_zyx={args.edge_taper_width_zyx} "
        f"edge_min_weight={args.edge_min_weight:.4f}"
    )

    if not args.no_cuda and torch.cuda.is_available():
        args.device = torch.device("cuda")
        logger.info(f"CUDA: {torch.cuda.get_device_name(0)}")
    else:
        args.device = torch.device("cpu")
        logger.info("Using CPU.")

    if args.batch_size_requested == "auto":
        args.batch_size = 1
        args.batch_size_auto = True
        args.batch_size_resolved = None
    else:
        args.batch_size = int(args.batch_size_requested)
        args.batch_size_auto = False
        args.batch_size_resolved = args.batch_size

    os.environ["RAVEN_CPU_WORKER_THREADS"] = str(args.cpu_worker_threads)
    args = _resolve_runtime_resources(args)

    return args


def _make_loader(dataset, args_obj):
    loader_kwargs = {
        "batch_size": int(args_obj.batch_size),
        "shuffle": False,
        "num_workers": int(getattr(args_obj, "num_workers_resolved", 0)),
        "pin_memory": (args_obj.device.type == "cuda"),
    }
    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["prefetch_factor"] = int(args_obj.prefetch_factor)
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["worker_init_fn"] = _dataloader_worker_init
    return DataLoader(dataset, **loader_kwargs)


def _is_oom_exception(exc):
    message = str(exc).lower()
    return "out of memory" in message or "not enough memory" in message or "cannot allocate memory" in message


def _clear_device_cache(device):
    gc.collect()
    if device.type == "cuda":
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _build_autotune_patch(norm_np, patch_shape_zyx, stride_zyx, args_obj):
    dataset = OrigDataThickPatches(
        "batch_autotune",
        torch.from_numpy(np.asarray(norm_np).copy()),
        max_patch_size=patch_shape_zyx,
        stride=stride_zyx,
    )
    patches = []
    sample_count = min(max(1, int(args_obj.batch_autotune_warmup_patches)), len(dataset))
    for index in range(sample_count):
        patches.append(dataset[index]["patch"])
    while len(patches) < sample_count:
        patches.append(patches[-1].clone())
    return torch.stack(patches, dim=0)


def _repeat_patch_batch(sample_patches_cpu, batch_size):
    if sample_patches_cpu.shape[0] >= batch_size:
        return sample_patches_cpu[:batch_size].contiguous()
    repeats = int(math.ceil(batch_size / sample_patches_cpu.shape[0]))
    return sample_patches_cpu.repeat((repeats, 1, 1, 1, 1))[:batch_size].contiguous()


def _autotune_try_forward(model, sample_patches_cpu, batch_size, args_obj, is_film_model, source_spacing_xyz, target_spacing_xyz):
    patches = _repeat_patch_batch(sample_patches_cpu, batch_size).to(args_obj.device)
    forward_kwargs = {}
    if is_film_model:
        source_spacing_tensor = torch.tensor(source_spacing_xyz, dtype=torch.float32, device=args_obj.device).unsqueeze(0)
        target_spacing_tensor = torch.tensor(target_spacing_xyz, dtype=torch.float32, device=args_obj.device).unsqueeze(0)
        signature = inspect.signature(model.module.forward if hasattr(model, "module") else model.forward)
        if "source_cond_input" in signature.parameters:
            forward_kwargs["source_cond_input"] = source_spacing_tensor.expand(batch_size, -1)
        if "target_cond_input" in signature.parameters:
            forward_kwargs["target_cond_input"] = target_spacing_tensor.expand(batch_size, -1)

    model.eval()
    before_rss = _current_rss_bytes()
    before_peak = _peak_rss_bytes()
    if args_obj.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args_obj.device)
    with torch.no_grad():
        with torch.amp.autocast(device_type=args_obj.device.type, enabled=args_obj.use_amp):
            preds, *_ = model(patches, **forward_kwargs)
        # Touch the output so lazy kernels complete before measuring memory.
        _ = float(preds.detach().float().mean().cpu())
    after_rss = _current_rss_bytes()
    after_peak = _peak_rss_bytes()
    if args_obj.device.type == "cuda":
        device_peak = int(torch.cuda.max_memory_allocated(args_obj.device))
    else:
        device_peak = max(0, after_peak - before_peak, after_rss - before_rss)
    del patches
    del preds
    _clear_device_cache(args_obj.device)
    return max(1, int(device_peak))


def _estimate_cpu_batch_size(sample_patches_cpu, single_batch_memory_bytes, args_obj):
    memory_budget = getattr(args_obj, "memory_budget_bytes", None)
    if memory_budget is None:
        return 1, "no memory budget detected"
    current_rss = _current_rss_bytes()
    usable_total = int(memory_budget * float(args_obj.max_ram_fraction))
    available_for_growth = max(0, usable_total - current_rss)
    sample_bytes = int(sample_patches_cpu[0].numel() * sample_patches_cpu[0].element_size())
    per_patch_bytes = max(sample_bytes * 8, single_batch_memory_bytes * 2)
    if per_patch_bytes <= 0:
        return 1, "could not estimate per-patch memory"
    estimated = max(1, int(available_for_growth // per_patch_bytes))
    estimated = min(estimated, int(args_obj.batch_autotune_max))
    return estimated, (
        f"budget={_format_bytes(memory_budget)} current_rss={_format_bytes(current_rss)} "
        f"usable_total={_format_bytes(usable_total)} per_patch_estimate={_format_bytes(per_patch_bytes)}"
    )


def _estimate_cuda_batch_size(single_batch_memory_bytes, args_obj):
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(args_obj.device)
    except Exception as exc:
        return 1, f"cuda memory query failed: {exc}"
    usable_free = int(free_bytes * float(args_obj.max_ram_fraction))
    per_patch_bytes = max(1, single_batch_memory_bytes * 2)
    estimated = max(1, int(usable_free // per_patch_bytes))
    estimated = min(estimated, int(args_obj.batch_autotune_max))
    return estimated, (
        f"cuda_free={_format_bytes(free_bytes)} cuda_total={_format_bytes(total_bytes)} "
        f"per_patch_estimate={_format_bytes(per_patch_bytes)}"
    )


def _ensure_resolved_batch_size(args_obj, norm_np, model, is_film_model, source_spacing_xyz, target_spacing_xyz, patch_shape_zyx, stride_zyx):
    if not getattr(args_obj, "batch_size_auto", False):
        return args_obj
    if getattr(args_obj, "batch_size_resolved", None):
        return args_obj

    logger.info("Auto-tuning batch_size from detected memory budget...")
    try:
        sample_patches_cpu = _build_autotune_patch(norm_np, patch_shape_zyx, stride_zyx, args_obj)
        single_batch_memory = _autotune_try_forward(
            model,
            sample_patches_cpu,
            1,
            args_obj,
            is_film_model,
            source_spacing_xyz,
            target_spacing_xyz,
        )
        if args_obj.device.type == "cuda":
            candidate, estimate_reason = _estimate_cuda_batch_size(single_batch_memory, args_obj)
        else:
            candidate, estimate_reason = _estimate_cpu_batch_size(sample_patches_cpu, single_batch_memory, args_obj)
        candidate = max(1, min(int(candidate), int(args_obj.batch_autotune_max)))
        logger.info(
            f"Batch autotune estimate: candidate={candidate} "
            f"single_batch_peak={_format_bytes(single_batch_memory)} {estimate_reason}"
        )

        while candidate > 1:
            try:
                _autotune_try_forward(
                    model,
                    sample_patches_cpu,
                    candidate,
                    args_obj,
                    is_film_model,
                    source_spacing_xyz,
                    target_spacing_xyz,
                )
                break
            except RuntimeError as exc:
                if not _is_oom_exception(exc):
                    raise
                logger.warning(f"Batch autotune candidate {candidate} failed with OOM; trying smaller batch.")
                _clear_device_cache(args_obj.device)
                candidate = max(1, candidate // 2)

        args_obj.batch_size = int(candidate)
        args_obj.batch_size_resolved = int(candidate)
        logger.info(f"Resolved batch_size={args_obj.batch_size} requested=auto")
    except Exception as exc:
        logger.warning(f"Batch autotune failed; falling back to batch_size=1: {exc}")
        args_obj.batch_size = 1
        args_obj.batch_size_resolved = 1
    return args_obj


# ---------------------------- Inference (single orientation) ----------------------------
def run_autoencoder_3d(
    img_filename,
    orig_data_normalized_zyx,
    params_model,
    model,
    logger_obj,
    args_obj,
    is_film_model,
    source_spacing_xyz,
    target_spacing_xyz,
    patch_shape_zyx,
    stride_zyx,
):
    size_z, size_y, size_x = orig_data_normalized_zyx.shape
    dataset = OrigDataThickPatches(
        img_filename,
        orig_data_normalized_zyx,
        max_patch_size=patch_shape_zyx,
        stride=stride_zyx,
    )
    loader = _make_loader(dataset, args_obj)
    padded_shape_zyx = dataset.volume.shape
    output_accum = torch.zeros(padded_shape_zyx, dtype=torch.float32, device="cpu")
    count_accum = torch.zeros(padded_shape_zyx, dtype=torch.float32, device="cpu")
    weight_mask = (
        get_window_weights(
            patch_shape_zyx,
            args_obj.window_type,
            edge_taper_width_zyx=getattr(args_obj, "edge_taper_width_zyx", (0, 0, 0)),
            edge_min_weight=getattr(args_obj, "edge_min_weight", 0.05),
        ).cpu()
        if args_obj.merging_method == "soft"
        else torch.ones(patch_shape_zyx, dtype=torch.float32).cpu()
    )

    source_spacing_tensor = None
    target_spacing_tensor = None
    if is_film_model:
        if source_spacing_xyz is None or target_spacing_xyz is None:
            raise ValueError("FiLM model requires source and target spacing.")
        source_spacing_tensor = torch.tensor(source_spacing_xyz, dtype=torch.float32, device=args_obj.device).unsqueeze(0)
        target_spacing_tensor = torch.tensor(target_spacing_xyz, dtype=torch.float32, device=args_obj.device).unsqueeze(0)

    signature = inspect.signature(model.module.forward if hasattr(model, "module") else model.forward)
    needs_source_cond = "source_cond_input" in signature.parameters
    needs_target_cond = "target_cond_input" in signature.parameters

    model.eval()
    with torch.no_grad():
        progress_bar = tqdm(total=len(loader), desc="patches_zyx", file=sys.stdout, ncols=98, leave=False)
        for batch in loader:
            patches = batch["patch"].to(args_obj.device)
            z_idx, y_idx, x_idx = batch["indices"][0].int(), batch["indices"][1].int(), batch["indices"][2].int()
            batch_size = patches.shape[0]
            forward_kwargs = {}
            if is_film_model:
                if needs_source_cond:
                    forward_kwargs["source_cond_input"] = source_spacing_tensor.expand(batch_size, -1)
                if needs_target_cond:
                    forward_kwargs["target_cond_input"] = target_spacing_tensor.expand(batch_size, -1)

            with torch.amp.autocast(device_type=args_obj.device.type, enabled=args_obj.use_amp):
                preds, *_ = model(patches, **forward_kwargs)
            preds = preds.float().cpu()

            patch_z, patch_y, patch_x = patch_shape_zyx
            for batch_index in range(batch_size):
                z_start, y_start, x_start = int(z_idx[batch_index]), int(y_idx[batch_index]), int(x_idx[batch_index])
                z_slice = slice(z_start, z_start + patch_z)
                y_slice = slice(y_start, y_start + patch_y)
                x_slice = slice(x_start, x_start + patch_x)
                output_accum[z_slice, y_slice, x_slice] += preds[batch_index, 0] * weight_mask
                count_accum[z_slice, y_slice, x_slice] += weight_mask

            if args_obj.device.type == "cuda":
                allocated_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
                reserved_gb = torch.cuda.memory_reserved(0) / (1024 ** 3)
                progress_bar.set_postfix(GPU_GB=f"{allocated_gb:.2f}A/{reserved_gb:.2f}R", refresh=False)
            progress_bar.update(1)
        progress_bar.close()

    eps = 1e-8
    merged_output = output_accum / torch.clamp(count_accum, min=eps)
    merged_output[count_accum < eps] = 0.0
    return merged_output[:size_z, :size_y, :size_x]


# ---------------------------- Stage Processing Logic ----------------------------
def process_one_stage(current_input_img, stage_scale_xyz, args, model, params_model, is_film, stage_label=None):
    logger.info(f"Resampling current stage with scale_xyz={_format_triplet(stage_scale_xyz)} ...")
    stage_input_resampled = _resample_sitk_image(current_input_img, stage_scale_xyz, args.order)
    resampled_np = sitk.GetArrayFromImage(stage_input_resampled)
    logger.info(f"  stage_input shape_zyx={tuple(int(v) for v in resampled_np.shape)}")

    resampled_min, resampled_max = resampled_np.min(), resampled_np.max()
    denom = resampled_max - resampled_min
    norm_np = (
        np.zeros_like(resampled_np, dtype=np.float32)
        if denom < 1e-8
        else ((resampled_np.astype(np.float32) - resampled_min) / denom) * 2.0 - 1.0
    )

    source_spacing_xyz = list(current_input_img.GetSpacing())
    target_spacing_xyz = list(stage_input_resampled.GetSpacing())

    args = _ensure_resolved_batch_size(
        args,
        norm_np,
        model,
        is_film,
        source_spacing_xyz,
        target_spacing_xyz,
        args.max_patch_size_zyx,
        args.stride_zyx,
    )

    if args.multi_orientation_avg:
        data_perms = [(0, 1, 2), (1, 0, 2), (2, 1, 0)]
        spacing_perms_xyz = [(0, 1, 2), (0, 2, 1), (2, 1, 0)]
        inverse_data_perms = [(0, 1, 2), (1, 0, 2), (2, 1, 0)]
        results_cpu = []

        for data_perm, spacing_perm, inverse_perm in zip(data_perms, spacing_perms_xyz, inverse_data_perms):
            rotated_data = np.transpose(norm_np, data_perm)
            source_spacing_for_perm = [source_spacing_xyz[index] for index in spacing_perm] if is_film else None
            target_spacing_for_perm = [target_spacing_xyz[index] for index in spacing_perm] if is_film else None
            out_rot = run_autoencoder_3d(
                "stage_inference",
                torch.from_numpy(rotated_data.copy()),
                params_model,
                model,
                logger,
                args,
                is_film,
                source_spacing_for_perm,
                target_spacing_for_perm,
                args.max_patch_size_zyx,
                args.stride_zyx,
            )
            results_cpu.append(torch.from_numpy(np.transpose(out_rot.cpu().numpy(), inverse_perm).copy()))

        out_tensor = torch.stack(results_cpu).mean(dim=0).float()
    else:
        out_tensor = run_autoencoder_3d(
            "stage_inference",
            torch.from_numpy(norm_np.copy()),
            params_model,
            model,
            logger,
            args,
            is_film,
            source_spacing_xyz,
            target_spacing_xyz,
            args.max_patch_size_zyx,
            args.stride_zyx,
        )

    out_tensor = out_tensor.cpu()
    out_min, out_max = out_tensor.min(), out_tensor.max()
    if (out_max - out_min).abs() < 1e-6:
        out_np = np.zeros_like(resampled_np, dtype=np.float32)
    else:
        scaled_01 = (
            (out_tensor - out_min) / (out_max - out_min)
            if args.net2out_rescaling == "linear"
            else (torch.clamp(out_tensor, -1, 1) + 1) / 2
        )
        out_np_float = (scaled_01 * (resampled_max - resampled_min) + resampled_min).numpy()
        try:
            original_dtype = resampled_np.dtype
            if np.issubdtype(original_dtype, np.integer):
                dtype_info = np.iinfo(original_dtype)
                out_np_float = np.clip(np.round(out_np_float), dtype_info.min, dtype_info.max)
            out_np = out_np_float.astype(original_dtype)
        except Exception:
            out_np = out_np_float.astype(np.float32)

    stage_output_sitk = sitk.GetImageFromArray(out_np)
    stage_output_sitk.CopyInformation(stage_input_resampled)

    return _apply_histogram_matching(stage_output_sitk, stage_input_resampled, args, stage_label=stage_label)


# ---------------------------- Main ----------------------------
def main():
    args = options_parse()
    start_total = time.time()
    in_path = Path(args.in_name).resolve()
    out_path = Path(args.out_name).resolve()
    out_stem, out_ext = _split_stem_and_ext(out_path)
    in_stem, in_ext = _split_stem_and_ext(in_path)

    if not out_ext:
        logger.warning("Output filename has no extension; SimpleITK writer selection may fail.")

    # --- Setup output directories ---
    if args.save_intermediate_stages:
        base_out_dir = out_path.parent / out_stem
        intermediate_dir = base_out_dir / "intermediate"
        final_dir = base_out_dir / "final"
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        final_dir.mkdir(parents=True, exist_ok=True)
        final_output_path = final_dir / f"{out_stem}{out_ext}"
        logger.info(f"Saving intermediate stages is ON. Final output will be in: {final_dir}")
    else:
        final_output_path = out_path
        intermediate_dir = out_path.parent

    if args.skip_existing and final_output_path.exists():
        logger.info(f"Final output exists; skipping: {final_output_path}")
        return

    # --- Load input and resolve geometry ---
    current_img = sitk.ReadImage(str(in_path))
    logger.info(f"Resolved histogram_matching_mode={args.histogram_matching_mode}")
    logger.info(f"Resolved multi_orientation_avg={args.multi_orientation_avg}")
    if args.robust_rescale_input:
        logger.info(
            "Resolved robust_rescale_input=True "
            f"percentiles=({_format_scalar(args.robust_rescale_low_percentile)}, {_format_scalar(args.robust_rescale_high_percentile)})"
        )
        logger.info("Applying robust intensity rescaling to initial image...")
        img_np = sitk.GetArrayFromImage(current_img)
        p_low, p_high = np.percentile(
            img_np,
            [float(args.robust_rescale_low_percentile), float(args.robust_rescale_high_percentile)],
        )
        img_np = np.clip(img_np, p_low, p_high)
        rescaled_img = sitk.GetImageFromArray(img_np)
        rescaled_img.CopyInformation(current_img)
        current_img = rescaled_img
    else:
        logger.info("Resolved robust_rescale_input=False")

    args = _resolve_geometry_spec(args, current_img)
    args.orientation_code = _get_orientation_code(current_img.GetDirection())
    native_shape_zyx = tuple(int(v) for v in sitk.GetArrayFromImage(current_img).shape)

    logger.info("Input geometry summary:")
    _log_orientation_summary(args.orientation_code)
    logger.info(f"  size_xyz={_format_triplet(args.input_size_xyz)}")
    logger.info(f"  spacing_xyz(mm)={_format_triplet(args.input_spacing_xyz, digits=6)}")
    logger.info(f"  shape_zyx={native_shape_zyx}")

    logger.info("Resolved geometry spec:")
    logger.info(f"  geometry_mode={args.geometry_mode}")
    logger.info(f"  requested_scale_xyz={_format_triplet(args.requested_scale_xyz, digits=6)}")
    logger.info(
        f"  requested_target_voxel_size_xyz(mm)={_format_triplet(args.requested_target_voxel_size_xyz, digits=6)}"
    )
    logger.info(f"  resolved_scale_xyz={_format_triplet(args.resolved_scale_xyz, digits=6)}")
    logger.info(
        f"  resolved_target_voxel_size_xyz(mm)={_format_triplet(args.resolved_target_voxel_size_xyz, digits=6)}"
    )
    logger.info(f"  resolved_output_size_xyz={_format_triplet(args.resolved_output_size_xyz)}")

    if args.iname_new is None:
        auto_ext = out_ext or in_ext
        auto_stem = out_stem or in_stem
        args.iname_new = str(out_path.parent / f"{auto_stem}_preprocessed_{_geometry_suffix(args)}{auto_ext}")

    # --- Load Model ---
    try:
        model, params_model, is_film = model_loading_wizard_ae_v2(args, logger)
        model.to(args.device)
        logger.info(f"Model loaded successfully. FiLM={is_film}")
    except Exception as exc:
        logger.exception(f"Model loading failed: {exc}")
        sys.exit(1)

    # --- Cascade Processing Loop ---
    total_scale_xyz = tuple(float(v) for v in args.resolved_scale_xyz)
    schedule = _compute_cascade_schedule(total_scale_xyz, args.cascade_max_step)
    logger.info(f"Processing with {len(schedule)} cascade stage(s): {schedule}")

    final_target_size_xyz = args.resolved_output_size_xyz
    final_target_spacing_xyz = args.resolved_target_voxel_size_xyz

    intermediate_files_to_delete = []
    current_input_path = in_path

    for stage_index, stage_scale_xyz in enumerate(schedule, 1):
        if stage_index == len(schedule):
            stage_output_path = final_output_path
        else:
            stage_filename = f"{out_stem}_stage_{stage_index}_of_{len(schedule)}{out_ext}"
            stage_output_path = intermediate_dir / stage_filename

        input_size_xyz = tuple(int(v) for v in current_img.GetSize())
        input_spacing_xyz = tuple(float(v) for v in current_img.GetSpacing())
        stage_requested_target_voxel_size_xyz = tuple(
            spacing / scale for spacing, scale in zip(input_spacing_xyz, stage_scale_xyz)
        )
        output_size_xyz = tuple(
            max(1, int(round(size * scale)))
            for size, scale in zip(input_size_xyz, stage_scale_xyz)
        )
        resolved_stage_scale_xyz = tuple(
            output_size / input_size
            for output_size, input_size in zip(output_size_xyz, input_size_xyz)
        )
        resolved_stage_target_voxel_size_xyz = tuple(
            spacing / scale for spacing, scale in zip(input_spacing_xyz, resolved_stage_scale_xyz)
        )
        stage_orientation_code = _get_orientation_code(current_img.GetDirection())

        logger.info("\n" + "=" * 80)
        logger.info(f"STARTING CASCADE STAGE {stage_index}/{len(schedule)}")
        logger.info(f"  input_file={current_input_path.name}")
        logger.info(f"  output_file={stage_output_path.name}")
        logger.info(f"  orientation={stage_orientation_code}")
        logger.info(f"  input size_xyz={_format_triplet(input_size_xyz)}")
        logger.info(f"  input spacing_xyz(mm)={_format_triplet(input_spacing_xyz, digits=6)}")
        logger.info(f"  requested_scale_xyz={_format_triplet(stage_scale_xyz, digits=6)}")
        logger.info(
            f"  requested_target_voxel_size_xyz(mm)={_format_triplet(stage_requested_target_voxel_size_xyz, digits=6)}"
        )
        logger.info(f"  output size_xyz={_format_triplet(output_size_xyz)}")
        logger.info(
            f"  resolved_target_voxel_size_xyz(mm)={_format_triplet(resolved_stage_target_voxel_size_xyz, digits=6)}"
        )
        logger.info(
            f"  output spacing_xyz(mm)={_format_triplet(resolved_stage_target_voxel_size_xyz, digits=6)}"
        )

        if len(schedule) > 1:
            logger.info("  final_target:")
            logger.info(f"    size_xyz={_format_triplet(final_target_size_xyz)}")
            logger.info(f"    spacing_xyz(mm)={_format_triplet(final_target_spacing_xyz, digits=6)}")

        stage_output_img = process_one_stage(
            current_img,
            stage_scale_xyz,
            args,
            model,
            params_model,
            is_film,
            stage_label=f"{stage_index}/{len(schedule)}",
        )
        sitk.WriteImage(stage_output_img, str(stage_output_path))
        logger.info(f"Successfully wrote stage {stage_index} output.")

        previous_input_path = current_input_path
        current_input_path = stage_output_path
        current_img = stage_output_img

        if previous_input_path != in_path:
            intermediate_files_to_delete.append(previous_input_path)

    logger.info("\n" + "=" * 80)

    if not args.save_intermediate_stages and intermediate_files_to_delete:
        logger.info("Cascade complete. Cleaning up temporary intermediate files...")
        for path_obj in intermediate_files_to_delete:
            try:
                path_obj.unlink()
                logger.info(f"Deleted: {path_obj}")
            except OSError as exc:
                logger.warning(f"Could not delete {path_obj}: {exc}")
    elif args.save_intermediate_stages:
        logger.info(f"Cascade complete. Intermediate stages saved in: {intermediate_dir}")

    logger.info(f"Final output is located at: {final_output_path}")
    logger.info(f"Total end-to-end script time: {time.time() - start_total:.2f}s")


if __name__ == "__main__":
    main()
