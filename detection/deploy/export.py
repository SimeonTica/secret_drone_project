"""PyTorch → ONNX → TensorRT. Milestone D8.

  - Export ONNX with a fixed input (batch × 3 × tile × tile); DEIM ships an exporter
    in third_party/DEIM/tools/deployment/.
  - Build the TensorRT engine ON THE JETSON (engines are device-specific): FP16 first,
    INT8 later with ~500 real aerial calibration tiles.
  - Check that deformable attention (grid_sample) exports cleanly.
  - Re-run the evaluation with the engine: must match PyTorch within ~1 point.
"""


def export_onnx(detector_config, checkpoint, out_path, batch=16, size=640):
    raise NotImplementedError("D8")
