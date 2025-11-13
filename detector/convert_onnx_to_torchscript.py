#!/usr/bin/env python3
"""
Convert ONNX model to TorchScript format.

This script loads an ONNX model and converts it to TorchScript (.pt) format
for use with PyTorch's TorchScript runtime.
"""

import os
import sys
import argparse
import torch
import onnx
from typing import Optional, Tuple


def convert_onnx_to_torchscript(
    onnx_path: str,
    output_path: Optional[str] = None,
    input_shape: Optional[Tuple[int, ...]] = None,
    device: str = "cpu",
) -> str:
    """
    Convert an ONNX model to TorchScript format.

    Args:
        onnx_path: Path to input ONNX model file
        output_path: Path to output TorchScript file (default: same as onnx_path with .pt extension)
        input_shape: Input shape for the model (default: inferred from ONNX model)
        device: Device to use for conversion ('cpu' or 'cuda')

    Returns:
        Path to the saved TorchScript model

    Raises:
        FileNotFoundError: If ONNX model file doesn't exist
        RuntimeError: If conversion fails
    """
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model file not found: {onnx_path}")

    print(f"Loading ONNX model from: {onnx_path}")

    # Load ONNX model to inspect its structure
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # Get input shape from ONNX model if not provided
    if input_shape is None:
        input_info = onnx_model.graph.input[0]
        input_shape = []
        for dim in input_info.type.tensor_type.shape.dim:
            if dim.dim_value:
                input_shape.append(dim.dim_value)
            elif dim.dim_param:
                # Dynamic dimension - use a default value
                print(f"Warning: Dynamic dimension '{dim.dim_param}' found, using default size 1")
                input_shape.append(1)
            else:
                # Unknown dimension - use default
                print("Warning: Unknown dimension found, using default size 1")
                input_shape.append(1)

        # If we couldn't determine a valid shape, use default (640, 640)
        # This handles cases where shape is [batch, channels, height, width]
        if len(input_shape) >= 4:
            # If we have [batch, channels, ?, ?] or similar, use default spatial size
            if input_shape[2] == 1 or input_shape[3] == 1:
                print("Using default input size (640, 640) for spatial dimensions")
                batch = input_shape[0] if input_shape[0] > 1 else 1
                channels = input_shape[1] if input_shape[1] > 1 else 3
                input_shape = [batch, channels, 640, 640]
        elif len(input_shape) == 0 or all(d == 1 for d in input_shape):
            # No valid shape detected, use default
            print("Could not determine input shape from ONNX model, " "using default (1, 3, 640, 640)")
            input_shape = [1, 3, 640, 640]

        print(f"Using input shape: {input_shape}")

    # Convert to tuple
    if isinstance(input_shape, list):
        input_shape = tuple(input_shape)

    # Create dummy input for tracing
    print(f"Creating dummy input with shape: {input_shape}")
    dummy_input = torch.randn(input_shape).to(device)

    # Load ONNX model using torch.onnx
    print("Converting ONNX to PyTorch...")
    try:
        # Method 1: Use torch.onnx.import_onnx_model (if available)
        # This is the recommended way in newer PyTorch versions
        try:
            model = torch.onnx.import_onnx_model(onnx_path)
            model.eval()
            model.to(device)
        except AttributeError:
            # Fallback: Use onnx2pytorch or manual conversion
            print("torch.onnx.import_onnx_model not available, trying alternative method...")
            raise NotImplementedError(
                "Direct ONNX to PyTorch conversion requires PyTorch >= 1.12. "
                "Please use onnx2pytorch or convert via intermediate format."
            )

        # Trace the model to create TorchScript
        print("Tracing model to create TorchScript...")
        with torch.no_grad():
            traced_model = torch.jit.trace(model, dummy_input)

        # Verify the traced model
        print("Verifying traced model...")
        with torch.no_grad():
            output = traced_model(dummy_input)
            print(f"Model output shape: {output.shape if hasattr(output, 'shape') else type(output)}")

        # Determine output path
        if output_path is None:
            base_name = os.path.splitext(onnx_path)[0]
            output_path = f"{base_name}.pt"

        # Save TorchScript model
        print(f"Saving TorchScript model to: {output_path}")
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        traced_model.save(output_path)

        print(f"✓ Successfully converted ONNX model to TorchScript: {output_path}")
        return output_path

    except Exception as e:
        print(f"Error during conversion: {e}")
        print("\nAlternative: Using onnxruntime with TorchScript wrapper")
        return convert_onnx_to_torchscript_wrapper(onnx_path, output_path, input_shape, device)


def convert_onnx_to_torchscript_wrapper(
    onnx_path: str,
    output_path: Optional[str] = None,
    input_shape: Optional[Tuple[int, ...]] = None,
    device: str = "cpu",
) -> str:
    """
    Alternative conversion method using ONNXRuntime with a TorchScript wrapper.

    This creates a wrapper class that uses ONNXRuntime internally but can be
    saved as TorchScript.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("onnxruntime is required for this conversion method. Install with: pip install onnxruntime")

    print("Using ONNXRuntime wrapper method...")

    # Create ONNXRuntime session
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        providers.insert(0, "CUDAExecutionProvider")

    session = ort.InferenceSession(onnx_path, providers=providers)

    # Get input/output names and shapes
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]

    if input_shape is None:
        input_shape = session.get_inputs()[0].shape
        # Replace None/unknown dimensions with defaults
        processed_shape = []
        for dim in input_shape:
            if dim is None or dim == "batch":
                processed_shape.append(1)
            else:
                processed_shape.append(dim)

        # If we have a 4D shape [batch, channels, height, width] and spatial dims are 1 or None, use default
        if len(processed_shape) >= 4:
            if processed_shape[2] == 1 or processed_shape[3] == 1:
                print("Using default input size (640, 640) for spatial dimensions")
                processed_shape[2] = 640
                processed_shape[3] = 640
            # Ensure we have at least batch and channel dimensions
            if processed_shape[0] == 1:
                processed_shape[0] = 1  # batch
            if processed_shape[1] == 1:
                processed_shape[1] = 3  # channels (RGB)
        elif len(processed_shape) == 0 or all(d == 1 for d in processed_shape):
            # No valid shape, use default
            print("Could not determine input shape, using default (1, 3, 640, 640)")
            processed_shape = [1, 3, 640, 640]

        input_shape = tuple(processed_shape)
        print(f"Using input shape: {input_shape}")

    # Create wrapper class
    class ONNXRuntimeWrapper(torch.nn.Module):
        def __init__(self, session, input_name, output_names):
            super().__init__()
            self.session = session
            self.input_name = input_name
            self.output_names = output_names

        def forward(self, x):
            # Convert torch tensor to numpy
            if isinstance(x, torch.Tensor):
                x_np = x.cpu().numpy()
            else:
                x_np = x

            # Run inference
            outputs = self.session.run(self.output_names, {self.input_name: x_np})

            # Convert outputs back to torch tensors
            if len(outputs) == 1:
                return torch.from_numpy(outputs[0])
            else:
                return tuple(torch.from_numpy(out) for out in outputs)

    # Create wrapper model
    wrapper_model = ONNXRuntimeWrapper(session, input_name, output_names)
    wrapper_model.eval()

    # Create dummy input
    dummy_input = torch.randn(input_shape).to(device)

    # Trace the wrapper
    print("Tracing wrapper model...")
    with torch.no_grad():
        traced_model = torch.jit.trace(wrapper_model, dummy_input)

    # Determine output path
    if output_path is None:
        base_name = os.path.splitext(onnx_path)[0]
        output_path = f"{base_name}_wrapped.pt"

    # Save
    print(f"Saving TorchScript model to: {output_path}")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    traced_model.save(output_path)

    print(f"✓ Successfully created TorchScript wrapper: {output_path}")
    print("  Note: This is a wrapper around ONNXRuntime, not a pure TorchScript model.")
    return output_path


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Convert ONNX model to TorchScript format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert with auto-detected input shape
  python convert_onnx_to_torchscript.py model.onnx

  # Convert with specified input shape
  python convert_onnx_to_torchscript.py model.onnx --input-shape 1 3 640 640

  # Convert and specify output path
  python convert_onnx_to_torchscript.py model.onnx -o model.pt

  # Convert for GPU
  python convert_onnx_to_torchscript.py model.onnx --device cuda
        """,
    )

    parser.add_argument("onnx_path", type=str, help="Path to input ONNX model file")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Path to output TorchScript file (default: same as input with .pt extension)",
    )
    parser.add_argument(
        "--input-shape",
        type=int,
        nargs="+",
        default=None,
        help="Input shape for the model (e.g., --input-shape 1 3 640 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device to use for conversion (default: cpu)",
    )

    args = parser.parse_args()

    try:
        input_shape = tuple(args.input_shape) if args.input_shape else None
        output_path = convert_onnx_to_torchscript(args.onnx_path, args.output, input_shape, args.device)
        print(f"\n✓ Conversion complete: {output_path}")
        return 0
    except Exception as e:
        print(f"\n✗ Conversion failed: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
