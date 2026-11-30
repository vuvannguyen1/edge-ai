# Edge AI Challenge 2026 – Lần 2: lưu trữ vòng loại và quá trình phát triển

Nhánh lưu trữ. **Model chung kết nằm ở nhánh [`detection-r10`](../../tree/detection-r10)**, firmware ở
`github.com/vuvannguyen1/edge-ai-firmware`.

Nhánh này giữ code, notebook, cấu hình và kết quả các thí nghiệm từ vòng loại (Việc 0 → 15) đến lúc chuẩn bị chung kết.
Đây là ảnh chụp thư mục làm việc ngày 30/11/2026. Lịch sử commit gốc chép trong `LICH_SU_COMMIT.md`.

## Không có trong nhánh này

- Dữ liệu BTC (`train/`, `test/`, `intent_*.csv`, `sample_submission.csv`): tải lại từ trang Kaggle của cuộc thi.
  Hình EDA có ảnh mẫu của BTC và ảnh thử trong `handoff_v13` (`test.png`, `*.raw`) cũng đã bỏ.
- Dữ liệu ngoài: ảnh đội tự chụp nằm ở `du_lieu_ngoai/` của nhánh `detection-r10`. COCO / Open Images dựng lại bằng
  `pipeline/tools/build_coco_oi.py` + `merge_split.py` (xem `DECLARATIONS.md`).
- Trọng số teacher MobileNetV2 (130 MB mỗi run) và các file `submission*.csv`.
- `.keras` của run phụ. Giữ `last.keras` của `g_s4_p3`, `v9_ft_g`, `v9_ft_v7`, `v7_s4_p3`, `v13_*_full` và model intent.
  Mọi run còn `summary.json`, `log.json`, `train_meta.json`, `split.json` cùng file `.tflite` nếu có.

## Kết quả vòng loại (Kaggle)

Điểm = 0,7 × mAP50 × 100 + 0,3 × Acc × 100. Intent public đạt 100% (nộp chỉ intent được 30,000), nên mAP_test = (LB − 30) / 70.

| Bài nộp | Run | Public | Private |
|---|---|---|---|
| Bài được chọn (của đồng đội) | không rõ | 98,958 | 98,894 |
| `v9_ft_g` INT8 (198.196 tham số) | `runs/v9_ft_g` | 98,425 | |
| `v13_big_full` (nộp sau hạn) | `runs/v13_big_full` | 98,100 | 98,135 |
| distill 320×240 | `runs/kd_320x240` | 97,778 | |
| run C 320×240 | `runs/det_320x240` | 97,609 | |

## Cấu trúc

- `pipeline/`: code chung (`common.py`, `tflite_utils.py`, `make_submission.py`), `det/` (detection), `intent/`
  (TextCNN vòng loại `train_intent.py`, chuyển IntentSLMQA `convert_slmqa.py`, luật `rules.py`), `loop/` (vòng lặp OV7670),
  `tools/`. Hướng dẫn chạy chi tiết: `pipeline/README.md`.
- `notebooks/`: notebook Kaggle từng việc (`kaggle_viec5` → `kaggle_viec16`), notebook train/xuất ở máy.
- `runs/`: kết quả từng thí nghiệm, kể cả `runs/loop/r01..r10` (r06 → r10 có trọng số đầy đủ ở nhánh `detection-r10`).
  `runs/loop/pending/`: 52 ảnh OV7670 đã chụp nhưng chưa gán nhãn.
- `eda/`: script EDA, bảng thống kê và hình tổng hợp.
- `handoff_v13/`, `handoff_v14/`: gói model gửi bạn làm firmware. `gui_dong_doi_intent/`: gói gửi bạn làm intent.
- `DECLARATIONS.md`: khai báo dữ liệu ngoài và trọng số pretrained (bản đầy đủ cả detection lẫn intent).
- `sua-14-11.md`: kế hoạch sửa ngày 14/11. `CLAUDE.md`: ghi chú bối cảnh và ràng buộc cuộc thi.

## Chạy lại

Clone nhánh, đặt dữ liệu BTC vào gốc repo rồi cài thư viện (`pip install -r requirements.txt`). Sau đó làm theo
`pipeline/README.md`. Ví dụ sinh lại submission từ file INT8 có sẵn:

```
python pipeline/make_submission.py --data . --det runs/v9_ft_g/det_int8.tflite \
    --intent runs/intent_v2/intent_int8.tflite --vocab runs/intent_v2/vocab.json --out submission.csv
```

Detection 320×240 cần đặt biến môi trường trước khi chạy: `EDGE_IMGSZ=320x240`, `EDGE_STRIDES=4,8,16` (head stride 4),
`EDGE_DET_K` theo `train_meta.json` của run.
- `firmware_backup/sdkconfig`: sdkconfig (ESP-IDF 5.3.2) lúc build firmware chung kết, đã che SSID / mật khẩu WiFi (`<dien_vao>`). Repo firmware chỉ có `sdkconfig.defaults`.
