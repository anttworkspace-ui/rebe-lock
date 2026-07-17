# AI Usage Write-up (Thể lệ mục 6.7 · tiêu chí "Câu chuyện AI" +5đ)

Đội dùng Claude như pair-programmer để dựng và nâng cấp PoC này. Điều đáng kể không phải
"AI viết code hộ", mà là **AI sai ở đâu và con người bắt lỗi thế nào** — vì đây là hệ thống
an toàn, không phải web app.

## AI hỗ trợ hiệu quả

- Scaffold kiến trúc module hóa bám đúng proposal (perception / world_model / planning /
  safety_kernel / vehicle / reasoning / hmi), thay vì `main.py + utils.py`.
- Viết Conv1D forward/backward thuần numpy + dựng ONNX graph thủ công bằng `onnx.helper`
  và test parity — chứng minh hiểu CNN ở mức toán tử, không chỉ gọi `torch.onnx.export`.
- Refactor Safety Kernel từ chuỗi `if` sang Rule Engine có tier arbitration.
- Sinh 9 kịch bản replay kèm kỳ vọng, 57 test, benchmark script.
- Prompt tiêu biểu: *"Chuyển planner từ if/else sang Risk(a) → argmin. Risk phải dựa trên
  đại lượng vật lý kiểm chứng được, không phải hệ số bịa. Kèm test chứng minh bất biến:
  phanh mạnh hơn ⇒ vận tốc va chạm nhỏ hơn."*

## AI sai — và đây là phần quan trọng nhất

1. **Mô hình risk đầu tiên sai về bản chất.** AI dùng `Risk = w/TTC`. Kết quả: ở TTC=0.11s hệ
   thống chọn *cảnh báo* thay vì phanh, vì "phanh đằng nào cũng không tránh được va chạm".
   Sai nguy hiểm: phanh luôn làm giảm động năng va chạm. Phải viết lại theo
   `v_impact² = v_closing² − 2·a·d`. Nếu tin AI ở bước này thì đã có một hệ thống an toàn
   *chọn không phanh khi sắp đâm*.
2. **R5 gate nhầm nguồn confidence.** AI dùng confidence *buồn ngủ* để chặn phanh, trong khi
   proposal nói rõ R5 là về confidence *nhận dạng vật thể* (51% người / 49% biển quảng cáo).
   Hệ quả: kịch bản buồn ngủ bị chặn phanh vô lý. Phải sửa sang `lead["confidence"]`.
3. **Áp một temperature cho mọi model.** AI định dùng chung T cho driver-monitor và object
   detector. Sai: mỗi model có phân phối confidence riêng. Tách thành 2 khoá config,
   detector để T=1.0 và ghi rõ "chưa fit".
4. **Kịch bản "microsleep" nhưng tài xế vẫn ALERT.** Generator EAR chỉ nhắm mắt 1 lần 12 frame
   trên 120 frame → PERCLOS không bao giờ vượt ngưỡng. Test vẫn xanh vì kỳ vọng đặt ở hành
   động chứ không ở trạng thái tài xế. Con người phải xem log mới phát hiện.
5. **Dataset synthetic quá dễ.** Model đạt accuracy 100%, temperature fit chạm biên grid (T=0.1)
   → calibration trở thành vô nghĩa. Phải thiết kế lại dataset có 40% mẫu ở vùng biên với nhãn
   Bernoulli thật sự ngẫu nhiên. Sau đó accuracy 91.7%, ECE 0.275→0.018 mới có ý nghĩa.
6. **CAN receive thiếu hardware filter** → ECU đọc nhầm frame telemetry, queue bị dồn.
7. **Fast-forward làm rớt frame** → kết quả replay khác realtime. Phải phân biệt semantics:
   camera live drop-oldest, replay file backpressure.

## Nguyên tắc xuyên suốt

**Fast Path an toàn hoàn toàn deterministic — không có LLM, không có sampling.** LLM chỉ nằm ở
Slow Path diễn giải, chạy thread nền, có test chứng minh LLM treo 300ms vẫn không kéo Fast Path
quá ngân sách. Đúng nguyên tắc "Safety by Architecture" của đề án: AI đề xuất, Safety Kernel
quyết định.

M��i ngưỡng do đội quyết định dựa trên proposal và vật lý; AI chỉ implement. Mọi con số trong
README là **đo được, chạy lại được**, không phải ước lượng.
