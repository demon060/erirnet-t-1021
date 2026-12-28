# IMX385 GBRG RAW12 integration

This branch adds a sensor-specific RAW front end without changing the existing
RGGB path.

## Working assumptions

- Frame: 1920 x 1080
- One little-endian uint16 word per pixel (2 bytes/pixel)
- 12-bit sample in LSB or MSB alignment; select explicitly at runtime
- Bayer phase: GBRG, packed channel order [G1,B,R,G2]
- Initial black level: 240 (may be supplied per CFA channel)
- Analog gain: 30 dB; reported register value 0x12C
- Target: 20 frames/s (50 ms/frame)
- Deployment envelope: 1 MiB SRAM, approximately 1 TOPS INT8 peak

## Tools

Run the NumPy-only packing and format tests:

    python scripts/raw/test_imx385_raw.py

Convert one frame:

    python scripts/raw/imx385_raw_tool.py \
      --input capture.bin \
      --output-prefix results/imx385_frame \
      --alignment lsb \
      --black-level 240 \
      --white-level 4095

Outputs:
- .packed_linear.npy: [4,540,960] float32 in [G1,B,R,G2] order; values below black level remain negative.
- .preview.png: quick-look demosaiced PNG, not a calibrated ISP rendering.

Add --save-training-u16 to save a BLC-normalized packed uint16 target in 0..65535.
That file is not a bit-exact copy of the sensor RAW.

## Validation required before model inference

1. Verify LSB/MSB alignment against a real frame and sensor/DMA configuration.
2. Verify GBRG phase after sensor crop/ROI/flip settings. Odd crop offsets change phase.
3. Measure separate black levels for [G1,B,R,G2]; do not assume all four are exactly 240.
4. Measure actual saturation code; 4095 is only the 12-bit theoretical maximum.
5. Capture dark and flat-field sequences at 30 dB / register 0x12C and fit sensor-specific Poisson-Gaussian parameters. Do not reuse Sony SID coefficients as IMX385 calibration.
6. Validate model receptive field and tile-vs-whole output before fixing tile/halo.
7. Measure peak live activations, weights, input/output buffers, scratch, alignment and DMA double buffers against the full 1 MiB SRAM limit.

At 1920x1080x20, a uint16 frame stream is about 82.9 MB/s before overhead.
The 1 TOPS figure is a peak operation rate, not a sustained throughput guarantee;
make the MAC/OPS convention and measured utilization explicit.


## Model channel compatibility

The existing ERIRNet-T and RAW NAFNet checkpoint paths in this repository were built around canonical packed RGGB channel semantics [R,G1,G2,B]. The IMX385 sensor packer emits [G1,B,R,G2]. The new inference entry point therefore permutes sensor channels to [R,G1,G2,B] before model execution and applies the inverse permutation to the output. Do not feed [G1,B,R,G2] directly to an RGGB-trained checkpoint.

For the C pre/post-processing path in deploy/c/nafnet_raw_io.[ch], compile with -DNAF_BAYER_GBRG to read the GBRG mosaic while preserving the model's canonical channel order. bl[4] remains in canonical model order [R,G1,G2,B]. This C adapter is for the 5-input-channel RAW NAFNetTiny pipeline; it does not itself provide a compiled ERIRNet-T runtime.

## ERIRNet-T PC inference

After a compatible ERIRNet-T checkpoint is available:

    python scripts/raw/imx385_erir_infer.py \
      --input capture.bin \
      --checkpoint erir_tiny_stage3_best.pth \
      --output-prefix results/imx385 \
      --alignment lsb \
      --black-level 240 \
      --core 256 --halo 64 \
      --check-tile

The script saves linear float32 NPY, uint16-container RAW output, and a demosaiced PNG preview. --check-tile compares tiled inference against whole-frame inference; inspect the reported error before selecting deployment tile and halo. The existing ERIRNet-T architecture is documented in this repository as an approximate reconstruction, not Samsung's official source.
