"""Đóng gói / đẩy model detection lên board qua WiFi (firmware: POST /model, xem main/infer.cc infer_det_update).

Gói = header 44 byte + file .tflite:
  "EDGM" | uint32 len | uint32 crc32(tflite) | float base_k | float thr[7]   (little-endian, packed)
base_k = det_k trong summary.json của run, thr = class_thresh.json (không có -> 0.35).

  python pipeline/loop/model_pkg.py --run runs/loop/r01 --board http://192.168.1.50 [--reset]
"""
import argparse, json, struct, urllib.request, zlib
from pathlib import Path

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def make_pkg(run_dir):
    run_dir = Path(run_dir)
    tfl = (run_dir / "det_int8.tflite").read_bytes()
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summ["imgsz"] == "320x240" and summ["strides"] == "4,8,16", "board chỉ nhận model 320x240, stride 4,8,16"
    assert summ.get("dtype", "int8") == "int8", "board chỉ chạy INT8"
    assert summ["params"] <= 200_000, f"{summ['params']} tham số > 200.000"
    tp = run_dir / "class_thresh.json"
    t = json.loads(tp.read_text(encoding="utf-8"))["thresholds"] if tp.exists() else {}
    thr = [float(t.get(n, 0.35)) for n in NAMES]
    crc = zlib.crc32(tfl) & 0xFFFFFFFF                      # = esp_rom_crc32_le(0, ...)
    hdr = b"EDGM" + struct.pack("<IIf7f", len(tfl), crc, float(summ["det_k"]), *thr)
    assert len(hdr) == 44
    return hdr + tfl


def post(board, path, data=b"", timeout=60):
    req = urllib.request.Request(board.rstrip("/") + path, data=data, method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def deploy(board, run_dir):
    return post(board, "/model", make_pkg(run_dir), timeout=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    ap.add_argument("--board", required=True, help="ví dụ http://192.168.1.50")
    ap.add_argument("--reset", action="store_true", help="xóa model trong flash (khởi động lại dùng model nhúng)")
    a = ap.parse_args()
    print(post(a.board, "/model?reset=1") if a.reset else deploy(a.board, a.run))
