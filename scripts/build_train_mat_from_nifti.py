#!/usr/bin/env python3
import argparse
import gzip
import json
import os
import struct
from typing import List, Tuple

import h5py
import numpy as np
from scipy.ndimage import zoom
try:
    import cv2
except Exception:
    cv2 = None

try:
    import nibabel as nib
except Exception:
    nib = None

DEFAULT_INPUT_ROOT = (
    "/SSD5_8TB/Daniel/09_registformer_hugging_face/"
    "mem_eff_registformer/data/synthrad2023_mr-ct_pelvis/train"
)
DEFAULT_OUTPUT_DIR = "/SSD5_8TB/Daniel/19_SynDiff/SynDiff/SynDiff_synthrad_data"
BASE_SPLIT_ROOT = (
    "/SSD5_8TB/Daniel/09_registformer_hugging_face/"
    "mem_eff_registformer/data/synthrad2023_mr-ct_pelvis"
)


def resize_with_aspect_and_pad(slice_2d: np.ndarray, target: int = 256) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Resize a 2D slice with aspect ratio preserved, then zero-pad to target x target.
    Returns the padded slice and padding information (y0, x0, new_h, new_w).
    """
    h, w = slice_2d.shape
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid slice shape: {slice_2d.shape}")

    scale = min(target / h, target / w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    src = slice_2d.astype(np.float32)
    if cv2 is not None:
        resized = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        scale_h = new_h / h
        scale_w = new_w / w
        resized = zoom(src, (scale_h, scale_w), order=1)

    canvas = np.zeros((target, target), dtype=np.float32)
    y0 = (target - new_h) // 2
    x0 = (target - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas, (y0, x0, new_h, new_w)


def unpad_and_resize(slice_256: np.ndarray, pad_info: Tuple[int, int, int, int], orig_h: int, orig_w: int) -> np.ndarray:
    """
    Reverse operation of resize_with_aspect_and_pad.
    Takes a 256x256 padded slice and restores it to original size.

    Args:
        slice_256: The 256x256 padded slice
        pad_info: Tuple of (y0, x0, new_h, new_w) from resize operation
        orig_h: Original height
        orig_w: Original width

    Returns:
        The unpadded and resized slice in original dimensions
    """
    y0, x0, new_h, new_w = pad_info

    # Remove padding
    unpadded = slice_256[y0 : y0 + new_h, x0 : x0 + new_w]

    # Resize back to original size
    if cv2 is not None:
        restored = cv2.resize(unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    else:
        scale_h = orig_h / new_h
        scale_w = orig_w / new_w
        restored = zoom(unpadded, (scale_h, scale_w), order=1)

    return restored.astype(np.float32)


def _dtype_from_nifti_code(code: int):
    mapping = {
        2: np.uint8,
        4: np.int16,
        8: np.int32,
        16: np.float32,
        64: np.float64,
        256: np.int8,
        512: np.uint16,
        768: np.uint32,
    }
    if code not in mapping:
        raise ValueError(f"Unsupported NIfTI datatype code: {code}")
    return mapping[code]


def load_nifti_volume(path: str) -> np.ndarray:
    """Load a NIfTI-1 .nii or .nii.gz volume without external dependencies."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        payload = f.read()

    if len(payload) < 352:
        raise ValueError(f"File too small to be valid NIfTI: {path}")

    sizeof_hdr_le = struct.unpack("<I", payload[0:4])[0]
    sizeof_hdr_be = struct.unpack(">I", payload[0:4])[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    elif sizeof_hdr_be == 348:
        endian = ">"
    else:
        raise ValueError(f"Invalid NIfTI header size in {path}")

    dim = struct.unpack(endian + "8h", payload[40:56])
    ndim = int(dim[0])
    if ndim < 3:
        raise ValueError(f"Expected >=3D volume, got ndim={ndim} in {path}")
    shape = tuple(int(x) for x in dim[1 : ndim + 1])

    datatype_code = struct.unpack(endian + "h", payload[70:72])[0]
    dtype = np.dtype(_dtype_from_nifti_code(datatype_code)).newbyteorder(endian)

    vox_offset = int(struct.unpack(endian + "f", payload[108:112])[0])
    scl_slope = struct.unpack(endian + "f", payload[112:116])[0]
    scl_inter = struct.unpack(endian + "f", payload[116:120])[0]

    count = int(np.prod(shape))
    arr = np.frombuffer(payload, dtype=dtype, count=count, offset=vox_offset).copy()
    arr = arr.reshape(shape, order="F").astype(np.float32)

    if np.isfinite(scl_slope) and scl_slope != 0:
        arr = arr * scl_slope + (scl_inter if np.isfinite(scl_inter) else 0.0)

    if arr.ndim > 3:
        arr = arr[..., 0]
    return arr


def load_volume(path: str, slice_axis: int) -> np.ndarray:
    if nib is not None:
        vol = nib.load(path).get_fdata(dtype=np.float32)
    else:
        vol = load_nifti_volume(path)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {vol.ndim}D at {path}")
    vol = np.moveaxis(vol, slice_axis, -1)
    return vol


def collect_patient_dirs(root: str) -> List[str]:
    patients = [
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    ]
    patients.sort()
    return patients


def process_pair(
    mr_path: str, ct_path: str, slice_axis: int, target: int
) -> Tuple[np.ndarray, np.ndarray, dict]:
    mr_vol = load_volume(mr_path, slice_axis=slice_axis)
    ct_vol = load_volume(ct_path, slice_axis=slice_axis)
    if mr_vol.shape != ct_vol.shape:
        raise ValueError(f"MR/CT shape mismatch: {mr_vol.shape} vs {ct_vol.shape}")

    h, w, num_slices = mr_vol.shape
    mr_slices = np.zeros((num_slices, target, target), dtype=np.float32)
    ct_slices = np.zeros((num_slices, target, target), dtype=np.float32)

    # Store padding info for the first slice (will be same for all slices)
    pad_info = None
    for i in range(num_slices):
        mr_slice, pad_info = resize_with_aspect_and_pad(mr_vol[:, :, i], target=target)
        ct_slice, _ = resize_with_aspect_and_pad(ct_vol[:, :, i], target=target)
        mr_slices[i] = mr_slice
        ct_slices[i] = ct_slice

    # Create metadata
    metadata = {
        "orig_height": int(h),
        "orig_width": int(w),
        "num_slices": int(num_slices),
        "pad_info": [int(x) for x in pad_info],  # [y0, x0, new_h, new_w]
    }

    return mr_slices, ct_slices, metadata


def save_h5_mat(path: str, data: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("data_fs", data=data.astype(np.float32), compression="gzip")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build SynDiff-style train MAT files from per-patient MR/CT NIfTI files."
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "val", "test", "one_patient"],
        help="Dataset split name used for default input root and output filename prefix.",
    )
    parser.add_argument(
        "--input-root",
        default=None,
        help="Root folder containing patient subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save data_train_mr.mat and data_train_ct.mat.",
    )
    parser.add_argument(
        "--mr-name",
        default="mr_preprocess_0to1.nii.gz",
        help="MR filename inside each patient folder.",
    )
    parser.add_argument(
        "--ct-name",
        default="ct_preprocess_0to1.nii.gz",
        help="CT filename inside each patient folder.",
    )
    parser.add_argument(
        "--slice-axis",
        type=int,
        default=-1,
        help="Slice axis in source volumes. Default: -1 (last axis).",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=256,
        help="Output 2D size (target_size x target_size).",
    )
    args = parser.parse_args()

    if args.input_root is None:
        args.input_root = os.path.join(BASE_SPLIT_ROOT, args.split)

    print(f"Using input_root={args.input_root}")
    print(f"Using output_dir={args.output_dir}")

    patient_dirs = collect_patient_dirs(args.input_root)
    if not patient_dirs:
        raise RuntimeError(f"No patient directories found under: {args.input_root}")

    missing = []
    skipped = []
    total_slices = 0

    os.makedirs(args.output_dir, exist_ok=True)
    mr_out = os.path.join(args.output_dir, f"data_{args.split}_mr.mat")
    ct_out = os.path.join(args.output_dir, f"data_{args.split}_ct.mat")
    # Remove stale outputs from interrupted runs.
    for p in (mr_out, ct_out):
        if os.path.exists(p):
            os.remove(p)

    print(f"Found {len(patient_dirs)} patient folders. Processing in sorted order.")

    # Dictionary to store patient metadata
    patient_metadata = {}

    with h5py.File(mr_out, "w") as f_mr, h5py.File(ct_out, "w") as f_ct:
        d_mr = f_mr.create_dataset(
            "data_fs",
            shape=(0, args.target_size, args.target_size),
            maxshape=(None, args.target_size, args.target_size),
            dtype=np.float32,
            chunks=(64, args.target_size, args.target_size),
            compression="gzip",
        )
        d_ct = f_ct.create_dataset(
            "data_fs",
            shape=(0, args.target_size, args.target_size),
            maxshape=(None, args.target_size, args.target_size),
            dtype=np.float32,
            chunks=(64, args.target_size, args.target_size),
            compression="gzip",
        )

        for idx, patient in enumerate(patient_dirs, start=1):
            pdir = os.path.join(args.input_root, patient)
            mr_path = os.path.join(pdir, args.mr_name)
            ct_path = os.path.join(pdir, args.ct_name)

            if not os.path.exists(mr_path) or not os.path.exists(ct_path):
                missing.append(patient)
                print(f"[{idx}/{len(patient_dirs)}] Missing MR/CT for {patient}, skipping.")
                continue

            try:
                mr_s, ct_s, metadata = process_pair(
                    mr_path=mr_path,
                    ct_path=ct_path,
                    slice_axis=args.slice_axis,
                    target=args.target_size,
                )
                n = mr_s.shape[0]
                if ct_s.shape[0] != n:
                    raise RuntimeError(f"Slice mismatch after processing: MR={n}, CT={ct_s.shape[0]}")
                start = total_slices
                end = start + n
                d_mr.resize((end, args.target_size, args.target_size))
                d_ct.resize((end, args.target_size, args.target_size))
                d_mr[start:end] = mr_s
                d_ct[start:end] = ct_s

                # Store metadata for this patient
                metadata["slice_start"] = start
                metadata["slice_end"] = end
                patient_metadata[patient] = metadata

                total_slices = end
                print(
                    f"[{idx}/{len(patient_dirs)}] {patient}: appended {n} slices "
                    f"(total={total_slices})."
                )
            except Exception as exc:
                skipped.append((patient, str(exc)))
                print(f"[{idx}/{len(patient_dirs)}] Error for {patient}, skipping: {exc}")

    if total_slices == 0:
        raise RuntimeError("No valid data collected; MAT files were not created.")

    # Save patient metadata as JSON
    metadata_file = os.path.join(args.output_dir, f"patient_metadata_{args.split}.json")
    with open(metadata_file, "w") as f:
        json.dump(patient_metadata, f, indent=2)
    print(f"\nSaved patient metadata: {metadata_file}")

    print("\nDone.")
    print(f"Saved MR: {mr_out} shape=({total_slices}, {args.target_size}, {args.target_size}) dtype=float32")
    print(f"Saved CT: {ct_out} shape=({total_slices}, {args.target_size}, {args.target_size}) dtype=float32")
    if missing:
        print(f"Missing files in {len(missing)} patients.")
    if skipped:
        print(f"Skipped {len(skipped)} patients due to errors.")


if __name__ == "__main__":
    main()
