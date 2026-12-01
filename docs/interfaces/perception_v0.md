# The `perception_v0` perception result interface

Audience: TV3 (control, embedded) and TV2 (FPGA). Source code: `runtime/types.py` (`pack`, `unpack`), checked in `tests/test_packet.py`.
Status: **draft v0**, not yet agreed with TV3 (S0). If the layout changes, increase `version`.

## 1. The four result tiers

| Tier | Content | Type | Size with model B | In the packet |
|---|---|---|---|---|
| 0 | Network output logits with a scale: `logit = q * scale` | int8 (4, 40, 80) + float32 | 12,800 bytes | optional |
| 1 | Class mask on the network input grid: 0 not road, 1 road not ours, 2 ego lane, 3 adjacent lane | uint8 (320, 640) | 204,800 bytes | optional |
| 2 | Camera-frame pixel coordinates: N free-space columns, M sample rows of the ego lane | float32 + uint8 flags | 424 bytes (N = 32, M = 8) | always |
| 3 | Like tier 2 but in the vehicle frame, in cm | float32 + uint8 flags | 424 bytes | always, **currently empty** |

Tier 3 needs the webcam calibration (S4). Without S4, every tier-3 value is NaN, every flag is 0, and the packet's `TIER3_CALIBRATED` bit is 0.

### Frame pixel coordinate system (tier 2)
- The origin is at the top-left corner of the camera frame (B: 1280 x 720). x increases to the right, y increases downwards. Pixel centers are at integers, as in OpenCV: pixel i covers the interval [i − 0.5, i + 0.5].
- The network only sees the crop region (0, 0, 1280, 600), resized to 640 x 320. Frame rows 600 to 719 (right at the hood) are **not seen**.
- Converting from the network grid to the frame: `x_frame = x0 + (x_grid + 0.5) * cw / gw − 0.5`, and likewise for y. For B: `x = 2 * x_grid + 0.5`, `y = 1.875 * y_grid + 0.4375`.
  The 3 x 3 matrix is in `Prepared.grid_to_frame`; inside the packet, the tier-0 and tier-1 blocks each carry their own 2 x 3 affine matrix.

### Tier 2: meaning of each field
Column i (i = 0..N−1, left to right; the column center on the grid is at `x = (i + 0.5) * W / N`):
- `col_x[i]`: the x of the column (frame pixels).
- `col_y[i]`: the top edge of the continuous "drivable" run counted from the bottom of the crop region upwards. This is the boundary between the highest drivable pixel and the non-drivable pixel directly above it.
  By default "drivable" is class 2 or 3. The packet's `DRIVABLE_CLASS1` bit set to 1 means class 1 is counted too.
- `col_flags[i]`: bit 0 `VALID` (the bottom pixel of the column is drivable); bit 1 `REACHES_TOP` (drivable up to the top row of the crop region, so the real free space may extend farther and `col_y` is only a bound).

Row k (k = 0 is the row nearest the vehicle, going progressively farther). By default the rows are evenly spaced from 98% to 60% of the grid height (B: grid rows 313 to 191, i.e. frame y from 587 to 359):
- `row_y[k]`: the y of the row (frame pixels).
- `row_left[k]`, `row_right[k]`: the left and right edges of the ego lane, taken at the outer boundaries of the class-2 run. `row_center[k]` is the midpoint of the two edges.
- `row_flags[k]`:

  | Bit | Name | Meaning |
  |---|---|---|
  | 0 | `LEFT` | left edge valid (does not touch the left image border) |
  | 1 | `RIGHT` | right edge valid (does not touch the right image border) |
  | 2 | `CENTER` | center valid (both edges present) |
  | 3 | `OBSTACLE` | inside the lane, a class-0 region (obstacle) is sandwiched between two class-2 runs; the lane edges are still taken at the two outer ends |
  | 4 | `FOUND` | the row has class-2 pixels (even if an edge touches the border) |

- When a row has several class-2 runs, the run is chosen as follows:
  - the first row (k = 0) picks the run that contains the vehicle axis (`ego_x_frac`, by default the middle of the image) or the run nearest to the vehicle axis;
  - each following row picks the run nearest to the center of the row just below it.

**An invalid value is NaN. Always read the flag before using the value.**

Post-processing modes (`runtime/postprocess.py`): `standard` (bilinear up to the input grid, then pick the class), `fast` (pick the class on the logit grid, then repeat pixels), `half` and `quarter` (bilinear up to the input grid divided by 2 or by 4).
Every mode outputs tier-2 coordinates in frame pixels; the coarse modes differ only in the sampling error (about 4 or 8 frame pixels horizontally) and in the size of the tier-1 mask (header `grid_w`, `grid_h`).
Which mode is really used still waits for measurements on real images (`30_eval`).

The default parameters (32 columns, 8 rows, 60% to 98%, `merge_max_gap_frac` 0.5) are in `config/pipeline_b.json` and are **not yet tuned on real webcam images**.

### Tier 3 (planned, no numbers yet)
- Axes: origin at the front bumper, in the middle of the vehicle. `fwd` points forward, `lat` is positive to the left, units cm.
- Fields: `col_lat_cm`, `col_fwd_cm`, `col_flags` (the same N columns as tier 2); `row_fwd_cm`, `row_left_cm`, `row_right_cm`, `row_center_cm`, `row_flags` (the same M rows).
- The fields are derived from tier 2 through a ground-plane homography once S4 exists. Fusion with radar and ultrasonic is done at a later layer, not in this packet.

## 2. Binary packet layout

Everything is little-endian, with no alignment padding in the header. In C, read it with `memcpy` or a `struct __attribute__((packed))`.
Each block is padded so that its length is divisible by 4.

### Header (80 bytes)

| Offset | Size | Field | Type | Notes |
|---|---|---|---|---|
| 0 | 4 | magic | char[4] | `PERC` |
| 4 | 2 | version | u16 | 0 |
| 6 | 2 | header_size | u16 | 80 |
| 8 | 4 | seq | u32 | frame sequence number, +1 per frame |
| 12 | 8 | t_capture_ns | u64 | the moment the frame was captured (`CLOCK_MONOTONIC`, ns), passed in by the caller; if not passed, the moment processing started |
| 20 | 8 | t_publish_ns | u64 | the moment of packing (`CLOCK_MONOTONIC`, ns) |
| 28 | 4 | flags | u32 | bit 0 has tier 0; bit 1 has tier 1; bit 2 tier 3 calibrated; bit 3 "drivable" counts class 1; bit 4 post-processing is NOT the standard variant (`fast`, `half` or `quarter`: tier 2 is computed on a coarser grid) |
| 32 | 2 | frame_w | u16 | camera frame, B: 1280 |
| 34 | 2 | frame_h | u16 | B: 720 |
| 36 | 2 | grid_w | u16 | the grid used to compute tier 2 (also the size of the tier-1 mask), B: 640 in the standard variant; `half` 320, `quarter` 160 |
| 38 | 2 | grid_h | u16 | B: 320 in the standard variant; `half` 160, `quarter` 80 |
| 40 | 2 | n_cols | u16 | N |
| 42 | 2 | n_rows | u16 | M |
| 44 | 16 | model | char[16] | ASCII, zero padded, e.g. `fsnet_m_p1s5` |
| 60 | 4 | payload_size | u32 | number of body bytes (excluding the header and the CRC) |
| 64 | 16 | t_pre_us, t_infer_us, t_post_us, t_tier2_us | u32 x 4 | time of each stage (µs) |

### Body

| Order | Field | Type | Number of elements |
|---|---|---|---|
| 1 | tier 2: col_x, col_y | f32 | N, N |
| 2 | tier 2: row_y, row_left, row_right, row_center | f32 | M, M, M, M |
| 3 | tier 3: col_lat_cm, col_fwd_cm | f32 | N, N |
| 4 | tier 3: row_fwd_cm, row_left_cm, row_right_cm, row_center_cm | f32 | M x 4 |
| 5 | flags: tier-2 col_flags, tier-2 row_flags, tier-3 col_flags, tier-3 row_flags | u8 | N, M, N, M (+ padding to a multiple of 4) |
| 6 | (if flags bit 0) tier 0: scale f32, c u16, h u16, w u16, reserved u16, affine 2 x 3 f32, then q int8 [c][h][w] | | 36 + c·h·w bytes (+ padding) |
| 7 | (if flags bit 1) tier 1: h u16, w u16, affine 2 x 3 f32, then m u8 [h][w] | | 28 + h·w bytes (+ padding) |

### Trailer
- CRC32 (u32), which is `zlib.crc32` (polynomial 0x04C11DB7, same as Ethernet), computed over the whole header and body.

### Packet size (N = 32, M = 8)

| Content | Bytes |
|---|---|
| Tier 2 + tier 3 (default) | **932** |
| + tier 0 (logits 4 x 40 x 80) | 13,768 |
| + tier 1 (mask 320 x 640) | 205,760 |
| both | 218,596 |

In general: `80 + 8·(2N + 4M) + 2(N + M) + padding + 4`.

## 3. Open points and what has not been measured
- The channel to TV3 (UDP, UART or shared memory) and the frame rate: not decided. With UART, the 932-byte packet at 921,600 baud takes about 10 ms.
- A common clock for `t_capture_ns` across the camera, radar and ultrasonic: not decided.
- Tier 3: waits for S4 (webcam calibration, ground-plane homography).
- Post-processing mode and the default resize method: not chosen, waiting for `30_eval` cell 4 (the pre-registered criteria are recorded in `CLAUDE.md`). The packet must declare the mode through flag bit 4 and `grid_w`, `grid_h`.
- Latency threshold: not set. The per-stage times on the A53 have not been measured; numbers on a Colab CPU or a PC do not represent the board.
