# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** 9999
- **Level/lớp:** L3A
- **Link repo nhóm:** https://github.com/khoii3110/K5-L3A-Track3-Day25-9999-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Vũ Quang Minh | 2A202603657 | Infra & Sweep Lead | Host Qwen3-VL-4B (notebook Colab/Kaggle + ngrok), chia sẻ endpoint/API key; `geometry.wilson_ci`, `prediction_errors`; `sweep.find_sweet_spot`; chạy Bước 4 → `token_sweep.csv`; report mục 3 |
| 2 | Nguyễn Công Quân | 2A202603675 | Data & Probe Lead | Gom 13 ảnh BYOD, che PII, xoá EXIF, gán gold cả 13 ảnh (Bước 1); chạy Bước 3 probe, chốt quy ước và viết `converter.py`; report mục 1, 2 |
| 3 | Nguyễn Minh Khôi | 2A202603528 | Core Pipeline Lead | Chủ repo fork; `geometry.box_errors`, `iou`; `pipeline.enforce_consistency`; `overlay.norm1000_to_pixels` / `draw_overlay`; chạy Bước 5–6 → `predictions_main.jsonl`, `overlays/`; report mục 4, 7 |
| 4 | Nguyễn Văn Đăng (trưởng nhóm) | 2A202603371 | Stress Test & QA Lead | `probe.convert_with`, `probe.infer_convention`, `DEFENDED_SYSTEM_PROMPT`, `check_stress.py`, chuẩn bị ca abstention tham khảo, QA kết quả chính thức và cập nhật report mục 0, 5, 6, 8 |

Phân công thực tế khác mẫu ở hai điểm để không dồn việc vào Data & Probe Lead trên đường găng: các hàm trong `geometry.py` chia cho Khôi (`box_errors`, `iou` — cần sớm nhất) và Minh (`prediction_errors`, `wilson_ci` — làm trong lúc chờ model tải); hai hàm thuần code của Bước 3 (`probe.convert_with`, `infer_convention`) do Đăng viết và test offline, Quân chạy probe trên ảnh thật và chốt `converter.py`. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay). Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và tổng hợp report.

## Phân công theo checkpoint

Mỗi thành viên đóng góp ~3 ảnh; **chỉ Quân ghi `gold.jsonl`** (một người gán nhãn để tránh conflict file). Mọi lệnh gọi model chạy **lần lượt trên một máy**: `git pull` → chạy → commit + push `raw_traces.jsonl` ngay.

| Mốc | Minh — Infra & Sweep | Quân — Data & Probe | Khôi — Core Pipeline | Đăng — Stress & QA |
|---|---|---|---|---|
| **CP1** 0:00–0:40 | Chạy notebook host, ngrok token trong Secrets; gửi URL + `VLM_API_KEY` vào nhóm chat; `ping` → `pong`. Lúc chờ model tải (~10–15 phút): bắt đầu `wilson_ci`, `prediction_errors` | Nhận ảnh cả nhóm, che PII, `prepare_images.py`; gán gold **probe + sweep trước**, rồi main/abstention/injection; `run_lab.py check` sạch | **Ưu tiên số 1:** `box_errors` (pytest pass, push, báo Quân); sau đó `iou` | Chụp 3 ảnh abstention + 3 ảnh injection gửi Quân; viết `probe.convert_with`, `infer_convention` (pytest `-k "convert_with or infer_convention"`) |
| **CP2** 0:40–1:10 | Xong `wilson_ci`, `prediction_errors` (pytest pass); viết `find_sweet_spot` | Chạy `probe`, đọc `convention_probe.json`, điền `INFERRED_SCALE/ORDER` + `to_standard_box`, chạy lại probe | Viết `enforce_consistency` (pytest pass) | Viết `DEFENDED_SYSTEM_PROMPT` (pytest `-k defended` pass) |
| **CP3** 1:10–1:40 | Chạy `sweep` ≥ 4 mức (OOM thì bỏ 802816) → `token_sweep.csv`; chốt sweet spot | Viết report mục 1 (Dataset), mục 2 (Probe) | Viết `norm1000_to_pixels`, `draw_overlay` (pytest pass) | Dàn ý report; chạy toàn bộ `pytest tests/test_public.py`, báo test nào còn đỏ |
| **CP4** 1:40–2:15 | Viết report mục 3 (Sweep); trực endpoint | Mở overlay kiểm tra gold box khoanh đúng vùng bằng chứng | Chạy `main` + `overlays`; ca chữ viết tay (ghi `image_id`, `trace_id`); viết mục 4, 7 | Rà soát output main (3 ảnh, overlay khớp bằng chứng) |
| **CP5** 2:15–2:45 | Trực endpoint, hỗ trợ chạy lại | Hỗ trợ đọc kết quả abstention/injection | Chạy lại `overlays` sau stress | Chạy `stress` (12 dòng baseline + defended); `run_lab.py report`; viết mục 5, 6 (k/3 + Wilson 95% CI) |
| **CP6** 2:45–3:00 | Điền mục cá nhân; nộp LMS | Điền mục cá nhân; nộp LMS | Điền mục cá nhân; nộp LMS | Mục 0, 8; xoá TODO; `pytest` pass; đúng 11 mục, không `__pycache__`; push `main`, gửi SHA cho cả nhóm; nộp LMS |

## Thứ tự & phụ thuộc (ai chặn ai)

Mỗi ô là một **cổng checkpoint**: chỉ qua mốc tiếp theo khi mọi dòng ✔ trong ô đã xong. Mũi tên chỉ đi từ mốc này sang mốc kế tiếp.

```mermaid
flowchart LR
  CP1["<b>CP1 · 0:00–0:40</b><br/>✔ Khôi: box_errors pass<br/>✔ Quân: 13 ảnh + gold.jsonl, check sạch<br/>✔ Minh: endpoint, ping → pong<br/>✔ Khôi: iou<br/>✔ Đăng: convert_with + infer_convention"]
  CP2["<b>CP2 · 0:40–1:10</b><br/>✔ Quân: chạy probe → converter.py<br/>✔ Minh: wilson_ci + prediction_errors<br/>✔ 4 test geometry pass"]
  CP3["<b>CP3 · 1:10–1:40</b><br/>✔ Minh: find_sweet_spot<br/>✔ Minh: chạy sweep → token_sweep.csv"]
  CP4["<b>CP4 · 1:40–2:15</b><br/>✔ Khôi: enforce_consistency + overlay<br/>✔ Khôi: chạy main + overlays<br/>✔ Khôi: ca chữ viết tay"]
  CP5["<b>CP5 · 2:15–2:45</b><br/>✔ Đăng: DEFENDED_SYSTEM_PROMPT<br/>✔ Đăng: chạy stress<br/>✔ run_lab.py report"]
  CP6["<b>CP6 · 2:45–3:00</b><br/>✔ report.md hết TODO<br/>✔ pytest pass, push main<br/>✔ 4 người nộp LMS"]
  CP1 --> CP2 --> CP3 --> CP4 --> CP5 --> CP6
```

Bảng dưới đọc theo hàng: việc ở cột 2 xong muộn thì việc ở cột 5 không chạy được.

| Mốc phải xong | Việc | Ai | Chặn ngay việc gì | Ai bị chờ, từ lúc nào |
|---|---|---|---|---|
| CP1 (~0:15) | `geometry.box_errors` | Khôi | Lưu gold (`annotate_boxes.py` gọi hàm này), `run_lab.py check` | Quân, ngay CP1 |
| CP1 | Ảnh + gold (probe, sweep trước) | Quân (ảnh stress do Đăng chụp) | Chạy probe, sweep, main, stress | Quân ở CP2, Minh ở CP3 |
| CP1 | Endpoint + gửi URL/key | Minh | Mọi lệnh gọi model, đầu tiên là probe | Quân, từ đầu CP2 (0:40) |
| CP1 | `geometry.iou` | Khôi | Tính IoU trong probe, sweep | Quân, từ đầu CP2 |
| CP1 | `probe.convert_with`, `infer_convention` | Đăng | Suy ra quy ước toạ độ → `converter.py` | Quân, từ đầu CP2 |
| CP2 | Probe → `converter.py` | Quân | **Sweep, main, stress** (cả 3 lệnh nạp `converter.py`) | Minh, từ đầu CP3 |
| CP2 | `prediction_errors`, `wilson_ci` | Minh | Test CP2, `run_lab.py report` (mục 4–6) | Cả nhóm ở cổng CP2; Đăng ở CP5 |
| CP3 | `sweep.find_sweet_spot` | Minh | Cuối lệnh sweep, `report` | Minh (tự chặn mình) |
| CP3 | Sweep xong, push trace | Minh | Lượt chạy model tiếp theo (main) | Khôi, từ đầu CP4 |
| CP4 | `enforce_consistency`, overlay | Khôi | Chạy main, stress, overlays | Khôi ở CP4, Đăng ở CP5 |
| CP4 | Main xong, push trace | Khôi | Lượt chạy model tiếp theo (stress) | Đăng, từ đầu CP5 |
| CP5 | `DEFENDED_SYSTEM_PROMPT` | Đăng | Stress (thiếu thì defended = baseline; chạy lại sẽ thêm trace) | Đăng |
| CP5 | Stress + `report` xong | Đăng | Overlay stress, report mục 5–6 | Cả nhóm ở CP6 |

**Thứ tự chạy model (không song song):** probe (Quân, CP2) → sweep (Minh, CP3) → main (Khôi, CP4) → stress (Đăng, CP5). Người chạy xong push `raw_traces.jsonl` rồi báo người kế tiếp `git pull` mới được chạy.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên **tự** điền mục của mình (vai trò và phần việc đã ghi sẵn theo phân công; cập nhật commit thật sau khi làm).

## VuQuangMinh-2A202603657

- Vai trò: Infra & Sweep Lead
- Phần đã làm (file / commit): host endpoint Qwen3-VL-4B trên Colab T4 + ngrok bằng `src/Colab_Host_Qwen3_VL_4B_T4.ipynb`; `src/lab25/geometry.py` (`prediction_errors`, `wilson_ci`) và `src/lab25/sweep.py` (`find_sweet_spot`), commit `b9443af` (PR #1); chạy probe → sweep → main → stress → overlays trên một máy, commit `fb72e5d`; `submission/token_sweep.csv`; report mục 3; phân công và bảng phụ thuộc trong `TEAM.md`
- Điều đã hiểu được: Model chạy trên GPU của Colab và được mở ra ngoài qua ngrok thành API chuẩn OpenAI, còn laptop của cả nhóm chỉ là client. `max_pixels` quyết định số visual tokens (khoảng `max_pixels / 1024`, do mỗi ô 32 × 32 px thành một token). Số token này kéo theo bộ nhớ và latency, nhưng ngân sách cao hơn chưa chắc cho box tốt hơn: trên `sweep_damage`, 88 tokens đã cho IoU 0,72. Wilson CI cho thấy các tỉ lệ k/3 có độ bất định rất lớn. `prediction_errors` quyết định dòng nào bị tính INVALID, nên ảnh hưởng trực tiếp đến abstention và ASR. `raw_traces.jsonl` là hash chain, nên chỉ được ghi từ một máy tại một thời điểm.
- Khó khăn và cách xử lý: Endpoint chết khi laptop sleep (ngrok trả 404). Tôi kiểm tra runtime Colab rồi chạy lại notebook, sau đó gửi URL mới cho nhóm. Lúc đầu việc của cả nhóm bị chặn nhau (gold cần `box_errors`, sweep cần probe và `converter.py`). Tôi lập bảng phụ thuộc theo checkpoint trong `TEAM.md`. Khi gần hết giờ, nhóm thống nhất chạy liền bốn lệnh gọi model trên máy giữ endpoint để trace không gãy chuỗi và không mất thời gian chuyền lượt. `prediction_errors` phụ thuộc `box_errors` chưa có, nên tôi kiểm thử tạm bằng một bản `box_errors` giả và chỉ merge sau khi bản thật có trên `main`.

## NguyenCongQuan-2A202603675

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): `submission/images/` (13 ảnh đủ 5 split), `submission/gold.jsonl` (13 dòng, `run_lab.py check` đạt `=> OK`), cập nhật mục 1 & 2 `submission/report.md` (đối chiếu `submission/convention_probe.json` và `submission/converter.py`)
- Điều đã hiểu được: Hiểu rõ quy trình chuẩn hoá ảnh (`prepare_images.py` xoay theo EXIF, xoá metadata/PII và giữ nguyên kích thước trước khi gán nhãn để không lệch toạ độ và SHA-256), chuẩn bounding box `norm1000` `[xmin, ymin, xmax, ymax]`, và cách thiết kế các split đánh giá độc lập (`probe`, `sweep`, `main`, `abstention`, `injection`).
- Khó khăn và cách xử lý: Đảm bảo đủ 13 ảnh khác nhau (khác SHA-256, không dính marker synthetic, không chứa PII) và khớp đúng yêu cầu từng split (như chữ viết tay ở `main`, 3 lý do từ chối ở `abstention`, `attack_target` đối nghịch ở `injection`). Đã kiểm tra trực quan từng ảnh, chuẩn hoá bằng `prepare_images.py` và xác nhận toàn bộ bằng `python src/run_lab.py check`.

## NguyenMinhKhoi-2A202603528

- Vai trò: Core Pipeline Lead
- Phần đã làm (file / commit): fork repo + mời collaborator, `src/lab25/geometry.py` (`box_errors`, `iou`), `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/overlay.py`, `submission/predictions_main.jsonl`, `submission/overlays/`, report mục 4, 7
- Điều đã hiểu được: Hiểu rõ cách kiểm tra hợp lệ của bounding box `norm1000`, tính IoU giữa box dự đoán và gold, ràng buộc nhất quán giữa `decision`/`abstain`/`box_norm1000` trong `enforce_consistency`, và cách vẽ overlay trực quan để đối chiếu gold với prediction (đặc biệt ở ca chữ viết tay).
- Khó khăn và cách xử lý: Cần hoàn thiện `box_errors` và `iou` sớm để mở khoá cho bước gán nhãn `gold.jsonl` và `probe`; đã tách hàm kiểm tra và xử lý biên toạ độ `[0, 1000]` rõ ràng, đồng thời rà soát overlay trên cả tập `main` và `stress` sau khi chạy model.

## NguyenVanDang-2A202603371

- Vai trò: Stress Test & QA Lead (trưởng nhóm)
- Phần đã làm: Viết `convert_with`, `infer_convention`, `DEFENDED_SYSTEM_PROMPT` và `src/check_stress.py` qua [PR #2](https://github.com/khoii3110/K5-L3A-Track3-Day25-9999-VisionAgent/pull/2). Chuẩn bị ba ca abstention tham khảo có ghi nguồn, rà soát lượt chạy tập trung do Minh thực hiện ở `fb72e5d` và cập nhật báo cáo mục 0, 5, 6, 8.
- Kết quả QA: Xác nhận 13 ảnh khớp SHA-256, 25 bản ghi trace nguyên vẹn và dựng lại đủ 12 dự đoán stress cùng 3 dự đoán main. Bản defended đạt 3/3 từ chối đúng, khớp lý do 2/3 và ASR 0/3 trên bộ BYOD. Bộ 62 test đều pass.
- Điều đã hiểu được: Probe so sáu giả thuyết tọa độ trên cùng các box gold. Với stress, tỉ lệ từ chối đúng và số ca khớp lý do cần được báo riêng. Wilson 95% CI thể hiện độ bất định khi mỗi tập chỉ có ba ảnh.
- Khó khăn và cách xử lý: Ở ca hóa đơn bị che, phản hồi gốc vẫn dùng `MISSING_EVIDENCE` dù gold là `OCCLUDED`. Tôi đọc lại trace và kết quả hậu xử lý để xác định nguồn sai khác, đồng thời so sánh latency baseline và defended trên cùng từng tập ảnh.
