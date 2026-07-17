# GuardianCo-Pilot — Proof-of-Capability Prototype

**Đội Rebe Lock · Automotive Hackathon 2026 · vertical chính: Connected Car Services**

Prototype chạy được của kiến trúc Guardian AI OS trong proposal — không phải slide, không phải
pseudo-code. Toàn bộ chạy trên edge, không gọi cloud.

```
Sensor (replay) → Perception (PERCLOS + CNN-ONNX + calibration)
    → World Model (multi-object Kalman tracking, TTC, Future World State 3s)
    → Planning (Risk(a) → argmin, deterministic)
    → Safety Kernel (Rule Engine R1–R5, arbitration bất biến)
    → CAN (python-can) → HMI Priority Matrix → Giải thích tiếng Việt (Slow Path)
```

## Chạy

```bash
pip install -r requirements.txt
python -m guardian.perception.train_export      # train CNN → export ONNX → parity check
python -m pytest tests/ -q                      # 60 tests
python -m guardian.replay.runner                # 9 kịch bản qua pipeline thật
python -m guardian.benchmark                    # bảng latency/RAM/CPU từng module
python demo/run_demo.py                         # demo end-to-end (thêm --fast để bỏ nhịp real-time)
python -m guardian.perception.fit_calibration   # fit temperature scaling, báo cáo ECE
```

## Số đo thật (máy dev, CPU-only, 1 core)

**Pipeline 3-thread, gộp toàn bộ 9 kịch bản replay:**

| stage | p50 | p99 | max | budget | |
|---|---|---|---|---|---|
| perception (PERCLOS+CNN-ONNX) | 0.044ms | 0.233ms | 0.917ms | 35ms | PASS |
| world_model (Kalman + association) | 0.181ms | 0.378ms | 2.150ms | 3ms | PASS |
| planning (argmin 4 candidate) | 0.062ms | 0.156ms | 0.236ms | 1ms | PASS |
| safety kernel (6 rule) | 0.012ms | 0.062ms | 0.153ms | 0.1ms | PASS |
| CAN round-trip | 0.051ms | 0.135ms | 0.273ms | 8ms | PASS |
| queue_wait (chờ scheduler) | 0.564ms | 1.287ms | 2.841ms | 50ms | PASS |
| **processing (tính toán thuần)** | **0.370ms** | **0.731ms** | **3.204ms** | 60ms | PASS |
| **fast_path (wall, capture→CAN)** | **0.935ms** | **1.861ms** | **3.351ms** | **100ms** | **PASS** |

`fast_path` là wall-clock nên bao gồm cả thời gian frame **nằm chờ trong queue**; `processing`
là chi phí tính toán thật. Tách hai chỉ số này ra vì lần chạy đầu từng thấy p99 vọt lên 110ms —
truy ra là **ONNX cold start** cộng scheduler của máy dev 1 core, không phải chi phí thuật toán.
Đã thêm warmup lúc khởi tạo (production không được để frame đầu tiên sau khi nổ máy trả giá đó)
và test chặn hồi quy. Sau khi sửa: p99 wall xấu nhất trên 9 kịch bản còn **3.04ms**.

- CNN drowsiness: **accuracy 91.7%** trên dataset có vùng biên thực sự mơ hồ (40% mẫu khó)
- **ONNX parity** numpy ↔ onnxruntime: `max|diff| = 1.19e-07`
- **Calibration**: ECE **0.275 → 0.018** (giảm 15×) sau temperature scaling
- **World Model scaling**: 1 obj 0.04ms · 5 obj 0.23ms · 20 obj 1.21ms (đo được O(N) — đây chính
  là lý do Risk Embedding trong proposal có giá trị khi scene đông)
- Peak RSS: 71.9 MB
- **9/9 kịch bản replay PASS** · **60 tests PASS** · Fast Path p99 xấu nhất 3.04ms

## Bằng chứng cho 4 mắt xích kỹ thuật

| Mắt xích | Bằng chứng | File |
|---|---|---|
| **CNN-ONNX** | 1D-CNN tự implement forward/backward bằng numpy, export ONNX graph thủ công qua `onnx.helper`, parity check 1.19e-07, benchmark inference | `perception/cnn_numpy.py`, `train_export.py`, `infer_onnx.py` |
| **LLM trên edge** | Guardian Agent tổng hợp context JSON (scene/driver/vehicle/safety) → LLM chỉ diễn giải. Phi-3-mini INT4 qua llama.cpp cắm bằng 1 dòng config; fallback template deterministic | `reasoning/explainer.py` |
| **AAOS/HMI** | Priority Matrix 5 trạng thái, Emergency UI tối giản (có test chứng minh không hiện text dài khi khẩn cấp) | `hmi/priority.py` |
| **CAN/python-can/TC397** | Frame 8-byte encode/decode, hardware filter `0x2A0`, round-trip thật. Sang `socketcan`/`vcan0`/TC397 chỉ đổi config | `vehicle/can_bus.py` |

## Những quyết định thiết kế đáng chú ý

**Planning là argmin, không phải if/else.** Risk mỗi hành động dựa trên **năng lượng va chạm còn lại**
(`v_impact² = v_closing² − 2·a·d`), không phải nghịch đảo TTC:

```
Risk(a) = w_impact · I(a) · urgency · (1 + severity) + comfort(a) + uncertainty(a)
a* = argmin Risk(a)
```

Hệ quả tự nhiên, không cần rule cứng nào:
- Chi phí comfort **teo dần theo urgency** — 0.1s trước va chạm thì không ai quan tâm êm ái.
- **Cảnh báo chỉ có giá trị nếu tài xế kịp phản ứng.** Nếu TTC < reaction time (1.2s) hoặc tài xế
  đang buồn ngủ → `p_react = 0` → cảnh báo vô dụng → hệ thống **tự động phanh sớm hơn**. Đây chính
  là điểm khác biệt cốt lõi so với ADAS ngưỡng cố định, và nó rơi ra từ hàm chi phí chứ không phải
  từ một câu `if fatigue`.
- Phanh gấp mà vẫn không tránh được va chạm → cộng thêm rủi ro bị tông từ sau.

**Safety Kernel là Rule Engine.** Mỗi luật là 1 class có `tier` arbitration bất biến
(EMERGENCY > HUMAN_OVERRIDE > PLANNING > COMFORT). Thêm luật = thêm 1 class, không sửa kernel —
có test chứng minh (`test_rule_engine_is_extensible_without_touching_kernel`).

**Calibration tách theo từng model.** `driver_monitor` T=0.17 (đã fit, ECE 0.275→0.018);
`object_detector` T=1.0 — **chưa fit vì chưa có detector thật**, và mượn T của model khác thì tệ hơn
là không hiệu chỉnh. R5 dùng confidence **của vật thể** (51% người / 49% biển quảng cáo — đúng ví dụ
trong proposal), không phải confidence buồn ngủ.

**Realtime vs replay có semantics khác nhau.** Camera live → `drop-oldest` (frame cũ là frame vô
dụng, không bao giờ để perception chờ control_thread). Replay file → backpressure, xử lý đủ mọi
frame để kết quả **tất định và lặp lại được** (có test `test_replay_is_deterministic_across_runs`).

**Không có magic number.** Toàn bộ ngưỡng nằm trong `guardian/config/guardian.yaml`, có test chứng
minh đổi config là đổi hành vi.

## Cấu trúc

```
guardian/
  config/       guardian.yaml · loader.py          ← mọi ngưỡng, không hardcode
  perception/   perclos.py · cnn_numpy.py · train_export.py · infer_onnx.py
                calibration.py · fit_calibration.py · engine.py
  world_model/  tracks.py (TrackedObject: id/class/covariance/history) · world.py · kalman.py
  planning/     planner.py (Risk→argmin) · safety_kernel.py (Rule Engine)
  vehicle/      can_bus.py
  reasoning/    explainer.py (Agent context → LLM)
  hmi/          priority.py
  replay/       scenarios.py (9 kịch bản có kỳ vọng) · runner.py
  telemetry/    logger.py (JSONL + model sha256 + config digest)
  pipeline.py   3 thread + queue · benchmark.py
demo/run_demo.py · tests/ (60 tests)
```

## Kịch bản replay (mỗi kịch bản có kỳ vọng kiểm chứng được)

| kịch bản | chứng minh |
|---|---|
| `cruise_safe` | không cảnh báo khi an toàn |
| `normal_blinks_no_false_alarm` | chớp mắt bình thường ≠ buồn ngủ (chống alert fatigue) |
| `drowsy_lead_braking` | microsleep tăng dần + xe trước phanh → leo thang tới R1 Emergency |
| `wet_road_early_intervention` | đường ướt → can thiệp sớm hơn |
| `pedestrian_crossing` | class-priority 1.4× cho người đi bộ |
| `low_confidence_detection` | R5: vật thể 52/48 → cảnh báo, không phanh gấp |
| `camera_loss_fallback` | R4: mất camera → không auto-brake bằng vision |
| `human_override` | R3: tài xế can thiệp → hủy mọi auto-action |
| `multi_object_cut_in` | data association giữ ID ổn định khi có xe cắt làn |

## Giới hạn trung thực

- **Perception input là EAR scalar từ replay tổng hợp**, chưa phải video → MediaPipe FaceMesh.
  Object detection dùng ground truth của kịch bản. Vòng 2: nối vào replay video Starter Pack V3;
  kiến trúc không đổi vì Perception chỉ là một module sau `PerceptionEngine.process()`.
- `object_detector` chưa được calibrate (T=1.0) — sẽ fit khi có detector thật.
- LLM backend mặc định là template; Phi-3 INT4 cắm vào khi có file GGUF.
- CAN chạy virtual bus in-process; sang vcan0/TC397 là đổi config.
- Latency đo trên x86 CPU, không phải Jetson Orin NX — con số tuyệt đối sẽ khác, nhưng **cấu trúc
  ngân sách** (Perception chiếm phần lớn, Safety Kernel ~0) sẽ giữ nguyên.
- Không có: MPC/POMDP, MLOps production (canary/drift), Vehicle Health ML, Learning Loop dài hạn.
  Đây là kiến trúc hóa trong proposal, không phải phần đã build.

## License

MIT. Deps: onnx/onnxruntime (MIT), python-can (LGPL-3.0), numpy (BSD), PyYAML (MIT).
