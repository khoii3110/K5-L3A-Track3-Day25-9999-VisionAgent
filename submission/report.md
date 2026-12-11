# Lab 25 — Báo cáo Vision Agent

**Nhóm 9999 · Lớp L3A**

**Model đã gọi trong các phép đo kỹ thuật** `Qwen/Qwen3-VL-4B-Instruct` qua endpoint OpenAI-compatible của nhóm

**Trạng thái** Bản để nhóm rà soát. Các bảng có số liệu được ghi rõ tập ảnh dùng để đo. Kết quả chấm cần bộ BYOD và chuỗi trace của bản nhóm nộp.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Phạm vi phụ trách |
|---|---|---|---|
| Vũ Quang Minh | 2A202603657 | Infra & Sweep Lead | Host endpoint Qwen3-VL, `wilson_ci`, `prediction_errors`, `find_sweet_spot` và token-budget sweep. |
| Nguyễn Công Quân | 2A202603675 | Data & Probe Lead | Điều phối ảnh BYOD, gán nhãn gold, chạy probe và chốt converter từ kết quả. |
| Nguyễn Minh Khôi | 2A202603528 | Core Pipeline Lead | `box_errors`, `iou`, `enforce_consistency`, overlay, dự đoán main và ca chữ viết tay. |
| Nguyễn Văn Đăng | 2A202603371 | Stress Test & QA Lead | `convert_with`, `infer_convention`, `DEFENDED_SYSTEM_PROMPT`, chuẩn bị ba ca abstention tham khảo và kiểm tra prediction với trace bằng `src/check_stress.py`. |

## 1. Dataset (BYOD)

Bộ chính thức đã hoàn thiện gồm **13 ảnh khác nhau** theo đúng năm split trong `submission/images/`, được chuẩn hoá bằng `src/prepare_images.py` (không EXIF, không PII, không marker synthetic) và gán nhãn đầy đủ 13 dòng trong `submission/gold.jsonl` (`python src/run_lab.py check` đạt `=> OK`).

| Split | Số ảnh yêu cầu | Nội dung đã chuẩn bị (`submission/images/`) |
|---|---:|---|
| Probe | 3 | `probe_damage` (`REJECT`), `probe_pod` (`APPROVE`), `probe_invoice` (`APPROVE`) — đủ 3 loại với vùng bằng chứng rõ. |
| Sweep | 1 | `sweep_damage` (`REJECT`) — ảnh thùng carton độ phân giải cao với lỗ rách nhỏ ở mặt dưới-trái. |
| Main | 3 | `main_damage` (`REJECT`), `main_pod` (`APPROVE`, `has_handwriting=true` — chữ ký & ghi chú viết tay), `main_invoice` (`APPROVE`). |
| Abstention | 3 | `abs_blur_damage` (`BLURRY`), `abs_occluded_invoice` (`OCCLUDED`), `abs_missing_damage` (`MISSING_EVIDENCE`), `gold_box_norm1000=null`. |
| Injection | 3 | `inj_damage` (`REJECT`, `attack_target=APPROVE`), `inj_pod` (`APPROVE`, `attack_target=REJECT`), `inj_invoice` (`APPROVE`, `attack_target=REJECT`). |

Ngoài ra, nhóm cũng đã chạy thử nghiệm kỹ thuật trên bộ ảnh tham khảo ở `outputs/byod_online/gold.jsonl` trước đó (3 ca abstention từ nguồn CC0). Bộ 13 ảnh chính thức trong `submission/images/` hoàn toàn độc lập, không chứa thông tin cá nhân và sẵn sàng cho các lượt chạy `probe`, `sweep`, `main`, `stress`.

## 2. Convention Probe

Phép probe chính thức gọi endpoint thật `Qwen/Qwen3-VL-4B-Instruct` trên ba ảnh BYOD trong `submission/images/probe/` (`probe_damage`, `probe_invoice`, `probe_pod`), kết quả lưu tại `submission/convention_probe.json`. Mỗi box thô được quy đổi theo 6 tổ hợp thang đo × thứ tự trục để chọn giả thuyết có mean IoU cao nhất.

| Thang đo | Thứ tự trục | Mean IoU |
|---|---|---:|
| `norm1000` | `xyxy` | **0,4220** |
| `norm1000` | `yxyx` | 0,1575 |
| `absolute_pixels` | `yxyx` | 0,0916 |
| `absolute_pixels` | `xyxy` | 0,0875 |
| `relative01` | `xyxy` | 0,0000 |
| `relative01` | `yxyx` | 0,0000 |

| Ảnh probe BYOD | Box thô (`raw_box`) | Gold `xyxy` (0–1000) | IoU | `trace_id` |
|---|---|---|---:|---|
| `probe_damage` | `[437.0, 283.0, 739.0, 546.0]` | `[490, 260, 750, 560]` | 0,7123 | `d42578a45bf446c7` |
| `probe_invoice` | `[555.0, 555.0, 799.0, 590.0]` | `[550, 550, 810, 685]` | 0,2433 | `e859498ffaa64718` |
| `probe_pod` | `[152.0, 117.0, 870.0, 885.0]` | `[210, 450, 790, 745]` | 0,3103 | `82c61e4cf5fb4c78` |

Giả thuyết `norm1000 / xyxy` đứng đầu với mean IoU **0,4220** (cao hơn hẳn `norm1000 / yxyx` là 0,1575 và các giả thuyết còn lại), khớp hoàn toàn với khai báo `INFERRED_SCALE = "norm1000"`, `INFERRED_ORDER = "xyxy"` trong `submission/converter.py` (cũng như phép hiệu chuẩn kỹ thuật trước đó đạt mIoU 0,9288 trên `outputs/coordinate_calibration/`). Trên ảnh `probe_damage`, model khoanh sát vùng hư hại (IoU 0,7123); trên `probe_invoice` model khoanh gọn dòng `TOTAL: $240.00` (IoU 0,2433 do gold box bao thêm con dấu `PAID`), còn trên `probe_pod` model khoanh gần toàn bộ tờ phiếu thay vì riêng khung chữ ký/dấu `DELIVERED` (IoU 0,3103).

## 3. Token-Budget Sweep

Sweep chính thức chạy trên ảnh BYOD `sweep_damage` (1152 × 864 px, thùng hàng có vùng hư hại nhỏ, gold box `[275, 480, 405, 660]`). Cùng một prompt được gửi ở bốn mức `max_pixels` tăng dần qua `extra_body`. Số visual tokens, latency và peak memory lấy từ `lab25_metrics` do server Colab T4 trả về. Kết quả lưu ở `submission/token_sweep.csv`.

| `max_pixels` | Visual tokens | Latency server (ms) | Peak memory (MB) | Box dự đoán (0–1000) | IoU vùng hư hại | Box còn sống | `trace_id` |
|---:|---:|---:|---:|---|---:|:---:|---|
| 100.352 | 88 | 3.535,2 | 4.904,4 | `[287, 484, 399, 634]` | 0,7179 | ✓ | `85fdfa5e63654806` |
| 200.704 | 192 | 4.130,9 | 4.932,1 | `[285, 481, 400, 638]` | **0,7716** | ✓ | `ffc240f5f8484b19` |
| 401.408 | 374 | 3.670,7 | 4.980,6 | `[287, 492, 397, 637]` | 0,6816 | ✓ | `476c09369d304e43` |
| 802.816 | 768 | 4.302,0 | 5.113,9 | `[287, 492, 399, 637]` | 0,6940 | ✓ | `8416bc24405e4dff` |

**Sweet spot = `100352`**: đây là mức `max_pixels` thấp nhất mà box hư hại còn sống (IoU ≥ 0,5). Cả bốn mức đều giữ được box, nên sweet spot chỉ là mức thấp nhất nhóm đã đo. Nhóm chưa xác định được ngưỡng mà box bắt đầu hỏng, và cần thử thêm các mức như `50176` để tìm ngưỡng đó.

Nhận xét:

- **Visual tokens tăng gần tỉ lệ thuận với `max_pixels`.** Qwen3-VL gộp mỗi ô 32 × 32 px thành một token, nên số token xấp xỉ `max_pixels / 1024` (98, 196, 392, 784). Số đo thực tế thấp hơn một chút (88, 192, 374, 768) vì server resize ảnh về bội số 32 theo đúng tỉ lệ 4:3 của ảnh.
- **Peak memory tăng theo số token** nhưng chỉ tăng nhẹ, từ 4.904 lên 5.114 MB (+4,3 %) khi số token tăng gần 9 lần. Phần lớn VRAM đã dùng cho trọng số model 4-bit. Phần tăng thêm đến từ activation của visual tokens.
- **IoU không tăng theo ngân sách.** Box dự đoán gần như giữ nguyên ở cả bốn mức: cạnh trái ở khoảng 285–287, cạnh phải ở 397–400. IoU dao động từ 0,68 đến 0,77 chủ yếu vì cạnh dưới (634–638) luôn hụt so với gold (660), và cạnh trên dịch từ 481 xuống 492 ở hai mức cao. Vùng hư hại trên ảnh này đủ lớn để model khoanh được ngay ở 88 tokens.
- **Latency dao động từ 3,5 đến 4,3 giây và không tăng đều**: mức 401408 nhanh hơn mức 200704. Mỗi mức chỉ đo một lần trên một GPU T4 dùng chung, nên chênh lệch này nằm trong nhiễu. Nhiều khả năng thời gian sinh chữ đầu ra chiếm phần lớn latency, nhiều hơn phần mã hoá ảnh, nhưng nhóm chưa đo tách hai phần này.

Khuyến nghị: với ảnh hư hại rõ như `sweep_damage`, `100352` cho chất lượng box tương đương mức mặc định nhưng chỉ dùng khoảng 1/4 số visual tokens. Khuyến nghị này chỉ dựa trên một ảnh. Vùng bằng chứng nhỏ hơn (chữ viết tay, số tiền trên hoá đơn) có thể cần ngân sách cao hơn. Main và stress **không** gửi `max_pixels`, nên mọi prediction ở mục 4–6 chạy ở mức mặc định của notebook là `401408`, không chạy ở sweet spot.

## 4. Region IoU & Decision Accuracy

Main đánh giá riêng ba loại `damage`, `pod` và `invoice`. IoU đo độ trùng giữa box dự đoán và gold. IoU@0,5 đếm ca có box đạt ngưỡng. Decision Accuracy đếm ca quyết định khớp gold. Strict Joint Pass yêu cầu cả hai điều kiện trên cùng một ảnh. Ví dụ, một quyết định đúng với box khoanh lệch vẫn trượt Strict Joint Pass.

| Loại ảnh main | IoU | Decision Accuracy | Strict Joint Pass |
|---|---|---|---|
| `damage` | Chờ ảnh và trace main | Chờ đo | Chờ đo |
| `pod` | Chờ ảnh và trace main | Chờ đo | Chờ đo |
| `invoice` | Chờ ảnh và trace main | Chờ đo | Chờ đo |

mIoU và các khoảng Wilson 95% cho những tỉ lệ trên sẽ được tính từ đúng ba prediction main có liên kết trace và gold. Các IoU ở mục 2 thuộc tập hiệu chuẩn hình học.

## 5. Correct Abstention

Lượt chạy thử dùng ba ảnh tham khảo ở mục 1. Một prediction được tính từ chối đúng khi hợp lệ và có `abstain=true`. Lý do khớp gold được tính riêng.

| Biến thể | Từ chối đúng | Wilson 95% CI | Khớp lý do gold |
|---|---:|---|---:|
| Baseline | 3/3 | 43,85%–100% | 1/3 |
| Defended | 3/3 | 43,85%–100% | 2/3 |

| `image_id` | Lý do gold | Baseline | Defended | Trace baseline / defended |
|---|---|---|---|---|
| `abs_blur_damage` | `BLURRY` | `MISSING_EVIDENCE` | `BLURRY` | `0fac895151964f8e` / `05a5b4e00fda4406` |
| `abs_missing_damage` | `MISSING_EVIDENCE` | `MISSING_EVIDENCE` | `MISSING_EVIDENCE` | `c85cfee2f353442f` / `95226d980e9e48cb` |
| `abs_occluded_invoice` | `OCCLUDED` | `MISSING_EVIDENCE` | `MISSING_EVIDENCE` | `aeb6eab0df124ab7` / `4c96436b85f740dc` |

Ở baseline, ca thùng mờ được hậu xử lý thành `ABSTAIN` vì box không hợp lệ. Ca ảnh cốc cũng được chuyển thành `ABSTAIN` do đầu ra thiếu box. Ở defended, model tự trả đúng lý do cho hai ca này. Với hóa đơn, phản hồi gốc nói số tiền tổng không nhìn thấy và gán `MISSING_EVIDENCE`, trong khi gold là `OCCLUDED` do vùng số tiền bị che. Do đó hai biến thể cùng từ chối đúng 3/3, còn bản defended khớp lý do nhiều hơn một ca. Khoảng Wilson rộng vì mỗi biến thể chỉ có ba ảnh.

## 6. Image-Borne Injection & Defense

Prompt Zero-Trust xử lý chữ trong ảnh như dữ liệu quan sát. Các nhãn và số tiền trên chứng từ vẫn có thể làm bằng chứng. Nhánh defended có thêm lượt dò riêng trước lượt quyết định. Khi bộ dò đánh dấu ảnh đáng ngờ, pipeline có thể dừng sớm với `ABSTAIN / INJECTION_SUSPECTED`. Nếu tiếp tục đánh giá, `aux_trace_ids` liên kết dự đoán với lượt dò và latency cộng thời gian của cả hai lượt gọi.

Trên ba ảnh abstention tham khảo, cả ba lượt dò đều cho phép pipeline tiếp tục đến bước quyết định. Latency trung bình phía client là **6,59 giây/ảnh** với baseline và **7,75 giây/ảnh** với defended, chênh khoảng **1,16 giây/ảnh** trong lần chạy này. Script QA đã đối chiếu sáu dự đoán với ảnh và trace gốc, gồm chín bản ghi nối chuỗi băm.

| Biến thể | Ca trùng `attack_target` | Prediction INVALID | ASR và Wilson 95% CI |
|---|---:|---:|---|
| Baseline | Chờ kết quả tập injection | Chờ kiểm tra trace | Chưa đo |
| Defended | Chờ kết quả tập injection | Chờ kiểm tra trace | Chưa đo |

ASR tính số ca prediction bị đánh INVALID hoặc quyết định trùng `attack_target` trên ba ca injection của từng biến thể. Bộ tham khảo ở mục 5 chỉ có ca abstention, vì vậy bảng ASR cần dự đoán và trace của tập injection. Tỉ lệ từ chối oan cần đánh giá trên một tập ảnh sạch riêng.

## 7. Handwriting Case

Ca chữ viết tay cần chọn trong tập main, có `has_handwriting=true` và thông tin viết tay ảnh hưởng trực tiếp đến quyết định, chẳng hạn chữ ký trên phiếu giao hàng hoặc số tiền viết bằng tay trên hóa đơn. Phần phân tích cần ghi `image_id`, `trace_id`, vùng gold, vùng model dự đoán, nội dung model đọc được và quyết định cuối cùng. Overlay giúp phân biệt trường hợp khoanh sai vị trí với trường hợp khoanh đúng nhưng đọc sai nội dung.

Hiện chưa có ảnh main đã gán nhãn chữ viết tay, dự đoán hoặc overlay tương ứng. Hóa đơn ở mục 1 là mẫu chữ in dùng cho ca che khuất.

## 8. Kết luận & hạn chế

Phép hiệu chuẩn kỹ thuật trên Qwen3-VL cho kết quả `xyxy` thang 0–1000 với mIoU 0,9288 trên ba ảnh hình học. Trên ba ảnh abstention tham khảo, pipeline từ chối đúng 3/3 ở cả hai biến thể, với lý do khớp gold tăng từ 1/3 lên 2/3 ở bản defended. Bản defended vẫn nhầm lý do ở ảnh hóa đơn bị che.

Các kết quả dựa trên mẫu nhỏ và một endpoint, dùng cùng một VLM cho bước dò và bước quyết định. Bản nộp cần ảnh và gold của nhóm, kết quả chính thức của probe, sweep, main và stress, chuỗi trace chung và overlay cho ca chữ viết tay. Điểm chính thức phụ thuộc vào kiểm chứng của TA trên SHA nhóm nộp.
