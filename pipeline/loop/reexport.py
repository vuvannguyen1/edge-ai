"""Xuất lại det_int8.tflite của một vòng loop từ last.keras, đúng như bước [3/5] của train_round.py.

Ảnh hiệu chỉnh INT8 = 150 ảnh BTC train/ (ngoài val) + 150 ảnh của runs/loop/rNN/data (ảnh thực Roboflow
+ ảnh OV7670 x ov_repeat), nên cần dựng lại thư mục data/ y như lúc train rồi mới export. Chọn ảnh theo seed cố định,
nên cùng phiên bản TensorFlow sẽ cho ra file .tflite trùng từng byte với file đã commit (kiểm bằng `git status`).

  python pipeline/loop/reexport.py --run runs/loop/r10

Cần: train/ của BTC (tải từ Kaggle) đặt ở thư mục gốc repo, du_lieu_ngoai/ (có trong repo).
Ghi đè runs/loop/rNN/det_int8.tflite và summary.json; data/ dựng tạm, xóa sau khi xong.
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import train_round as tr                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="ví dụ runs/loop/r10")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")                       # Windows: in tiếng Việt khi chuyển hướng ra file
    run = (tr.ROOT / a.run).resolve()
    rep = json.loads((run / "round.json").read_text(encoding="utf-8"))["ov_repeat"]
    assert (tr.ROOT / "train" / "images").is_dir(), "thiếu train/ của BTC ở thư mục gốc repo (tải từ Kaggle)"
    data = run / "data"
    shutil.rmtree(data, ignore_errors=True)
    n_real, n_ov, n_v = tr.build_data(data, rep)
    print(f"data: ảnh thực {n_real} + ảnh OV {n_ov} x{rep}; OV valid {n_v}")
    try:
        r = subprocess.run([tr.PY, str(tr.PIPE / "det" / "export_det.py"), "--data", ".", "--run", str(run),
                            "--weights", "last.keras", "--extra-data", str(data)],
                           cwd=tr.ROOT, env={**tr.ENV, "KERAS_BACKEND": "tensorflow"})
    finally:
        shutil.rmtree(data, ignore_errors=True)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
