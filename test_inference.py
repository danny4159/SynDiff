#!/usr/bin/env python3
"""
Test inference script for SynDiff.
Loads trained models, runs inference on test data, and saves outputs as NIfTI files.
"""

import argparse
import json
import os
import struct
import gzip
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn

# Import from main training script
from train import (
    Diffusion_Coefficients,
    Posterior_Coefficients,
    get_time_schedule,
    sample_from_model,
    extract_slice,
    create_slice_grid,
)
from dataset import CreateDatasetSynthesis
from backbones.ncsnpp_generator_adagn import NCSNpp
import backbones.generator_resnet

try:
    import cv2
except Exception:
    cv2 = None
from scipy.ndimage import zoom


def debug_print(args, message: str) -> None:
    if args.debug_shapes:
        print(f"[debug] {message}")


def load_raw_mat_shape(mat_path: str, variable: str = "data_fs") -> Tuple[int, ...]:
    with h5py.File(mat_path, "r") as f:
        return tuple(np.array(f[variable]).shape)


def load_checkpoint(path: str, map_location):
    # PyTorch >=2.6 defaults weights_only=True; force full-load compatibility.
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def unpad_and_resize(
    slice_256: np.ndarray,
    pad_info: Tuple[int, int, int, int],
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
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
        scale_h = orig_h / new_h if new_h > 0 else 1
        scale_w = orig_w / new_w if new_w > 0 else 1
        restored = zoom(unpadded, (scale_h, scale_w), order=1)

    return restored.astype(np.float32)


def restore_volume_shape(
    resized_volume: np.ndarray, metadata: Dict
) -> np.ndarray:
    """
    Restore a volume from 256x256 size back to original dimensions.

    Args:
        resized_volume: Volume of shape (num_slices, 256, 256)
        metadata: Metadata dict containing orig_height, orig_width, pad_info

    Returns:
        Restored volume of shape (orig_height, orig_width, num_slices)
    """
    # Accept both (N, 256, 256) and (N, 1, 256, 256).
    if resized_volume.ndim == 4 and resized_volume.shape[1] == 1:
        resized_volume = resized_volume[:, 0, :, :]
    elif resized_volume.ndim != 3:
        raise ValueError(f"Unexpected resized_volume shape: {resized_volume.shape}")

    # dataset.py transposes MAT slices as (N, W, H) when loading 3D data.
    # Undo that here so pad_info from MAT generation still applies to (H, W).
    resized_volume = np.transpose(resized_volume, (0, 2, 1))

    num_slices = resized_volume.shape[0]
    orig_h = metadata["orig_height"]
    orig_w = metadata["orig_width"]
    pad_info = metadata["pad_info"]

    restored_volume = np.zeros((orig_h, orig_w, num_slices), dtype=np.float32)

    for i in range(num_slices):
        restored_volume[:, :, i] = unpad_and_resize(
            resized_volume[i], pad_info, orig_h, orig_w
        )

    return restored_volume


def save_nifti_volume(data: np.ndarray, filepath: str) -> None:
    """
    Save a 3D numpy array as a NIfTI-1 .nii.gz file without external dependencies.
    Assumes shape is (height, width, depth) and preserves that axis order.
    """
    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape={data.shape}")

    # NIfTI header values
    sizeof_hdr = 348
    dim = [3] + list(data.shape) + [1, 1, 1, 1]  # ndim=3, then sizes, then unused
    datatype = 16  # float32
    bitpix = 32

    # Create minimal NIfTI header
    header = bytearray(352)

    # Write fixed fields (little-endian)
    struct.pack_into("<I", header, 0, sizeof_hdr)  # sizeof_hdr
    struct.pack_into("8s", header, 4, b"ni1\x00\x00\x00\x00\x00")  # magic
    struct.pack_into("<h", header, 16, 0)  # extents
    struct.pack_into("<h", header, 18, 0)  # session_error
    struct.pack_into("<B", header, 20, 0)  # regular
    struct.pack_into("<B", header, 21, 0)  # dim_info

    # dim array
    for i, d in enumerate(dim[:8]):
        struct.pack_into("<h", header, 40 + i * 2, d)

    struct.pack_into("<f", header, 56, 0.0)  # intent_p1
    struct.pack_into("<f", header, 60, 0.0)  # intent_p2
    struct.pack_into("<f", header, 64, 0.0)  # intent_p3
    struct.pack_into("<h", header, 68, 0)  # intent_code

    struct.pack_into("<h", header, 70, datatype)  # datatype
    struct.pack_into("<h", header, 72, bitpix)  # bitpix

    struct.pack_into("<h", header, 74, 0)  # slice_start
    struct.pack_into("<f", header, 76, 1.0)  # pixdim[1] (x voxel size)
    struct.pack_into("<f", header, 80, 1.0)  # pixdim[2] (y voxel size)
    struct.pack_into("<f", header, 84, 1.0)  # pixdim[3] (z voxel size)
    struct.pack_into("<f", header, 88, 0.0)  # pixdim[4]

    struct.pack_into("<f", header, 108, 352.0)  # vox_offset
    struct.pack_into("<f", header, 112, 1.0)  # scl_slope
    struct.pack_into("<f", header, 116, 0.0)  # scl_inter

    struct.pack_into("<h", header, 120, 0)  # slice_end
    struct.pack_into("<B", header, 122, 0)  # slice_code
    struct.pack_into("<B", header, 123, 2)  # xyzt_units (mm)

    struct.pack_into("<f", header, 124, 0.0)  # cal_max
    struct.pack_into("<f", header, 128, 0.0)  # cal_min
    struct.pack_into("<f", header, 132, 0.0)  # slice_duration
    struct.pack_into("<f", header, 136, 0.0)  # toffset
    struct.pack_into("<I", header, 140, 0)  # glmax
    struct.pack_into("<I", header, 144, 0)  # glmin

    # Extension and description
    description = (
        f"SynDiff output - {data.shape[0]}x{data.shape[1]}x{data.shape[2]}"
    )
    desc_bytes = description.encode("utf-8")[:80]
    struct.pack_into(f"{len(desc_bytes)}s", header, 148, desc_bytes)

    # Write header and data
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with gzip.open(filepath, "wb") as f:
        f.write(header)
        f.write(data.astype(np.float32).tobytes(order="F"))


def run_inference(args):
    """Run inference on test data and save outputs."""
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    mr_mat_path = os.path.join(args.data_dir, f"data_test_{args.contrast1}.mat")
    ct_mat_path = os.path.join(args.data_dir, f"data_test_{args.contrast2}.mat")
    if os.path.exists(mr_mat_path):
        debug_print(args, f"raw MAT {args.contrast1}: {mr_mat_path} shape={load_raw_mat_shape(mr_mat_path)}")
    if os.path.exists(ct_mat_path):
        debug_print(args, f"raw MAT {args.contrast2}: {ct_mat_path} shape={load_raw_mat_shape(ct_mat_path)}")

    # Load models
    print(f"Loading models from {args.checkpoint_path}...")
    gen_diffusive_1 = NCSNpp(args).to(device)
    gen_diffusive_2 = NCSNpp(args).to(device)
    gen_non_diffusive_2to1 = backbones.generator_resnet.define_G(
        netG="resnet_6blocks", gpu_ids=[args.gpu]
    )

    # Load checkpoint
    checkpoint = load_checkpoint(args.checkpoint_path, map_location=device)

    # Handle both content.pth format (full checkpoint) and individual model files
    if "gen_diffusive_1_dict" in checkpoint:
        # Full checkpoint format
        gen_diffusive_1.load_state_dict(checkpoint["gen_diffusive_1_dict"])
        gen_diffusive_2.load_state_dict(checkpoint["gen_diffusive_2_dict"])
        gen_non_diffusive_2to1.load_state_dict(checkpoint["gen_non_diffusive_2to1_dict"])
        print("Loaded from full checkpoint (content.pth format)")
    else:
        # Individual model file format
        print("Warning: Loading individual model files. Make sure you have all required models.")
        # Try to load from parent directory with best checkpoint naming
        model_dir = os.path.dirname(args.checkpoint_path)
        try:
            gen_diffusive_1.load_state_dict(
                load_checkpoint(os.path.join(model_dir, "gen_diffusive_1_best_1.pth"), map_location=device)
            )
            gen_diffusive_2.load_state_dict(checkpoint)  # Load the provided checkpoint as gen_diffusive_2
            gen_non_diffusive_2to1.load_state_dict(
                load_checkpoint(os.path.join(model_dir, "gen_non_diffusive_2to1_best_1.pth"), map_location=device)
            )
            print("Loaded individual model files from same directory")
        except Exception as e:
            print(f"Error loading individual models: {e}")
            print("Please provide the full content.pth checkpoint instead")
            raise

    gen_diffusive_1.eval()
    gen_diffusive_2.eval()
    gen_non_diffusive_2to1.eval()

    # Load metadata for test split
    metadata_path = os.path.join(args.data_dir, "patient_metadata_test.json")
    with open(metadata_path, "r") as f:
        patient_metadata = json.load(f)

    # Setup diffusion coefficients
    coeff = Diffusion_Coefficients(args, device)
    pos_coeff = Posterior_Coefficients(args, device)
    T = get_time_schedule(args, device)

    # Load test dataset
    dataset_test = CreateDatasetSynthesis(
        phase="test",
        input_path=args.data_dir,
        contrast1=args.contrast1,
        contrast2=args.contrast2,
        slice_as_sagittal=args.slice_as_sagittal,
    )
    debug_print(args, f"dataset length={len(dataset_test)}")
    if len(dataset_test) > 0:
        sample_x, sample_y = dataset_test[0]
        debug_print(
            args,
            f"dataset[0] {args.contrast1} shape={tuple(sample_x.shape)}, "
            f"{args.contrast2} shape={tuple(sample_y.shape)}",
        )
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    to_range_0_1 = lambda x: (x + 1.0) / 2.0

    # Process each patient
    output_dir = os.path.join(args.output_path, "test_outputs")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nRunning inference on {len(patient_metadata)} patients...")
    print(f"Outputs will be saved to {output_dir}")

    with torch.no_grad():
        # Collect all outputs
        all_outputs_dir1 = []
        all_outputs_dir2 = []
        all_inputs_mr = []
        all_inputs_ct = []
        slice_idx = 0

        for batch_idx, (x_val, y_val) in enumerate(data_loader_test):
            real_data = x_val.to(device, non_blocking=True)
            source_data = y_val.to(device, non_blocking=True)
            if batch_idx == 0:
                debug_print(
                    args,
                    f"batch[0] tensors: real_data={tuple(real_data.shape)}, "
                    f"source_data={tuple(source_data.shape)}",
                )

            all_inputs_mr.append(to_range_0_1(real_data).cpu().numpy())
            all_inputs_ct.append(to_range_0_1(source_data).cpu().numpy())

            # Direction 1: MR -> CT
            x1_t = torch.cat((torch.randn_like(real_data), source_data), axis=1)
            if batch_idx == 0:
                debug_print(args, f"batch[0] model input MR->CT x1_t={tuple(x1_t.shape)}")
            output_dir1 = sample_from_model(pos_coeff, gen_diffusive_1, args.num_timesteps, x1_t, T, args)
            if batch_idx == 0:
                debug_print(args, f"batch[0] sampler output MR->CT={tuple(output_dir1.shape)}")
            output_dir1 = to_range_0_1(output_dir1).cpu().numpy()
            if batch_idx == 0:
                debug_print(args, f"batch[0] numpy output MR->CT={tuple(output_dir1.shape)}")
            all_outputs_dir1.append(output_dir1)

            # Direction 2: CT -> MR
            x2_t = torch.cat((torch.randn_like(source_data), real_data), axis=1)
            if batch_idx == 0:
                debug_print(args, f"batch[0] model input CT->MR x2_t={tuple(x2_t.shape)}")
            output_dir2 = sample_from_model(pos_coeff, gen_diffusive_2, args.num_timesteps, x2_t, T, args)
            if batch_idx == 0:
                debug_print(args, f"batch[0] sampler output CT->MR={tuple(output_dir2.shape)}")
            output_dir2 = to_range_0_1(output_dir2).cpu().numpy()
            if batch_idx == 0:
                debug_print(args, f"batch[0] numpy output CT->MR={tuple(output_dir2.shape)}")
            all_outputs_dir2.append(output_dir2)

            slice_idx += real_data.shape[0]

    # Concatenate all batches
    all_outputs_dir1 = np.concatenate(all_outputs_dir1, axis=0)
    all_outputs_dir2 = np.concatenate(all_outputs_dir2, axis=0)
    all_inputs_mr = np.concatenate(all_inputs_mr, axis=0)
    all_inputs_ct = np.concatenate(all_inputs_ct, axis=0)
    debug_print(args, f"concatenated outputs MR->CT={all_outputs_dir1.shape}")
    debug_print(args, f"concatenated outputs CT->MR={all_outputs_dir2.shape}")
    debug_print(args, f"concatenated inputs {args.contrast1}={all_inputs_mr.shape}")
    debug_print(args, f"concatenated inputs {args.contrast2}={all_inputs_ct.shape}")

    # Save per-patient outputs
    print("\nSaving per-patient outputs...")
    for patient_id, metadata in patient_metadata.items():
        slice_start = metadata["slice_start"]
        slice_end = metadata["slice_end"]
        num_slices = slice_end - slice_start

        # Extract patient slices
        patient_output_dir1 = all_outputs_dir1[slice_start:slice_end]
        patient_output_dir2 = all_outputs_dir2[slice_start:slice_end]
        patient_input_mr = all_inputs_mr[slice_start:slice_end]
        patient_input_ct = all_inputs_ct[slice_start:slice_end]
        debug_print(
            args,
            f"{patient_id} sliced tensors: "
            f"{args.contrast1}_input={patient_input_mr.shape}, "
            f"{args.contrast2}_input={patient_input_ct.shape}, "
            f"mr_to_ct={patient_output_dir1.shape}, ct_to_mr={patient_output_dir2.shape}",
        )
        debug_print(
            args,
            f"{patient_id} metadata: orig_h={metadata['orig_height']}, "
            f"orig_w={metadata['orig_width']}, num_slices={metadata['num_slices']}, "
            f"pad_info={tuple(metadata['pad_info'])}, slice_range=({slice_start}, {slice_end})",
        )

        # Restore to original size
        patient_restored_dir1 = restore_volume_shape(patient_output_dir1, metadata)
        patient_restored_dir2 = restore_volume_shape(patient_output_dir2, metadata)
        patient_restored_mr = restore_volume_shape(patient_input_mr, metadata)
        patient_restored_ct = restore_volume_shape(patient_input_ct, metadata)
        debug_print(
            args,
            f"{patient_id} restored volumes: "
            f"{args.contrast1}_input={patient_restored_mr.shape}, "
            f"{args.contrast2}_input={patient_restored_ct.shape}, "
            f"mr_to_ct={patient_restored_dir1.shape}, ct_to_mr={patient_restored_dir2.shape}",
        )

        # Create output patient directory
        patient_output_dir = os.path.join(output_dir, patient_id)
        os.makedirs(patient_output_dir, exist_ok=True)

        # Save NIfTI files
        input_path_mr = os.path.join(patient_output_dir, "input_mr.nii.gz")
        input_path_ct = os.path.join(patient_output_dir, "input_ct.nii.gz")
        output_path_dir1 = os.path.join(patient_output_dir, "syndiff_output_mr_to_ct.nii.gz")
        output_path_dir2 = os.path.join(patient_output_dir, "syndiff_output_ct_to_mr.nii.gz")

        save_nifti_volume(patient_restored_mr, input_path_mr)
        save_nifti_volume(patient_restored_ct, input_path_ct)
        save_nifti_volume(patient_restored_dir1, output_path_dir1)
        save_nifti_volume(patient_restored_dir2, output_path_dir2)
        debug_print(
            args,
            f"{patient_id} saved volumes with header dims matching shape "
            f"{patient_restored_dir1.shape} (H, W, D)",
        )

        print(
            f"Saved {patient_id}: {num_slices} slices, "
            f"restored to {metadata['orig_height']}x{metadata['orig_width']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser("SynDiff test inference")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, default="/SSD5_8TB/Daniel/19_SynDiff/SynDiff/SynDiff_synthrad_data", help="Data directory")
    parser.add_argument("--output_path", type=str, default="/SSD5_8TB/Daniel/19_SynDiff/SynDiff/results", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for inference")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--debug_shapes", action="store_true", help="Print shape flow for debugging")
    parser.add_argument("--slice_as_sagittal", action="store_true", default=False, help="Slice as sagittal instead of axial")

    # Dataset parameters
    parser.add_argument("--contrast1", type=str, default="mr", help="Contrast 1")
    parser.add_argument("--contrast2", type=str, default="ct", help="Contrast 2")

    # Model parameters (should match training config)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--num_channels", type=int, default=2)
    parser.add_argument("--num_channels_dae", type=int, default=64)
    parser.add_argument("--n_mlp", type=int, default=3)
    parser.add_argument("--ch_mult", nargs="+", type=int, default=[1, 1, 2, 2, 4, 4])
    parser.add_argument("--num_timesteps", type=int, default=4)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--attn_resolutions", default=(16,))
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--resamp_with_conv", action="store_false", default=True)
    parser.add_argument("--conditional", action="store_false", default=True)
    parser.add_argument("--fir", action="store_false", default=True)
    parser.add_argument("--fir_kernel", default=[1, 3, 3, 1])
    parser.add_argument("--skip_rescale", action="store_false", default=True)
    parser.add_argument("--resblock_type", default="biggan")
    parser.add_argument("--progressive", type=str, default="none")
    parser.add_argument("--progressive_input", type=str, default="residual")
    parser.add_argument("--progressive_combine", type=str, default="sum")
    parser.add_argument("--embedding_type", type=str, default="positional")
    parser.add_argument("--fourier_scale", type=float, default=16.0)
    parser.add_argument("--not_use_tanh", action="store_true", default=False)
    parser.add_argument("--nz", type=int, default=100)
    parser.add_argument("--z_emb_dim", type=int, default=256)
    parser.add_argument("--t_emb_dim", type=int, default=256)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--beta_min", type=float, default=0.1)
    parser.add_argument("--beta_max", type=float, default=20.0)
    parser.add_argument("--use_geometric", action="store_true", default=False)
    parser.add_argument("--centered", action="store_false", default=True)

    args = parser.parse_args()

    run_inference(args)
