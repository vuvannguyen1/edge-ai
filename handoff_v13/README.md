# Gói mô hình detection cho ESP32-S3 (Việc 13)

| File | Input (rộng x cao) | MAC | RAM tensor đỉnh* | Ảnh thật mAP50** | 
|---|---|---|---|---|
| det_mid_256x192_int8.tflite (đo trước) | 256x192 | 114 triệu | 768 KB | 0,703 |
| det_big_320x240_int8.tflite | 320x240 | 224 triệu | 1200 KB | 0,716 |
| det_small_160x160_int8.tflite | 160x160 | 59 triệu | 400 KB | 0,631 |

\* Chưa gồm phần phụ của TFLite Micro; đặt arena trong PSRAM và đọc `arena_used_bytes()` để biết số thật.
\** Đo trên bản cùng cấu hình có giữ val (phiên A). Các file ở đây học toàn bộ dữ liệu nên không có số đo riêng.

Toán tử cần đăng ký: ADD, CONV_2D, DEPTHWISE_CONV_2D, RESIZE_NEAREST_NEIGHBOR.

## Tiền xử lý
Ảnh QVGA RGB888 (đúng thứ tự R, G, B) -> resize cả khung về input (kiểu INTER_AREA; không crop, không thêm viền)
-> `q = round(pixel / 255 / input_scale) + input_zero`, kẹp [-128, 127]. Với 320x240 không cần resize.

## Hậu xử lý (chuẩn: post_reference.py)
1. Khử lượng tử: `v = (q - zero) * scale`, thông số từng đầu ra nằm trong decode.json. Nhận diện đầu ra theo shape.
2. Mỗi ô 12 kênh: tx, ty, tw, th, obj, rồi 7 lớp bottle, cup, phone, book, mouse, box, toy_car. `s(v)` là sigmoid.
   `cx = (cột + 2s(tx) - 0.5)*stride`, `cy = (hàng + 2s(ty) - 0.5)*stride`,
   `w = (2s(tw))^2*base`, `h = (2s(th))^2*base`, `score = s(obj)*s(lớp)`.
3. Ngưỡng score 0,35, NMS từng lớp IoU 0,5, tối đa 20 box, rồi đổi box về ảnh 320x240.

## Kiểm tra trước khi nối camera
`test_input_int8_<cỡ>.raw` là input đã lượng tử; nạp thẳng vào model, kết quả phải khớp `test_expected` trong decode.json
(lớp giống nhau, IoU >= 0,95). Ảnh gốc: test.png, test_rgb888_320x240.raw.

## Cần báo lại
Thời gian suy luận (ms, trung bình và lớn nhất trong 50 lần), arena thật, tổng thời gian chụp -> có box. Mục tiêu < 5 giây.
