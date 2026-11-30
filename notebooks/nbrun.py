"""Hàm dùng chung cho các notebook train: tìm gốc dự án, chọn đúng môi trường Python, chạy lệnh và in log trực tiếp.

Notebook chỉ cần thư viện chuẩn của Python, nên kernel nào cũng chạy được. Việc train thật diễn ra ở tiến trình con:
  - .venv-torch : detection / teacher trên GPU (KERAS_BACKEND=torch)
  - .venv-tf    : intent, tạo submission (TensorFlow, CPU)
"""
import json, os, queue, shutil, subprocess, sys, threading, time
from pathlib import Path


def _find_root():
    p = Path(__file__).resolve().parent
    for d in [p, *p.parents]:
        if (d / "classes.txt").exists() and (d / "pipeline").is_dir():
            return d
    raise RuntimeError("Không tìm thấy gốc dự án (thư mục chứa classes.txt và pipeline/)")


ROOT = _find_root()
PIPE = ROOT / "pipeline"
PY_TORCH = ROOT / ".venv-torch" / "Scripts" / "python.exe"
PY_TF = ROOT / ".venv-tf" / "Scripts" / "python.exe"


def _kill_tree(pid):
    """Dừng tiến trình và mọi tiến trình con của nó (python.exe trong venv là bộ khởi chạy, train thật là tiến trình con)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def stop_all():
    """Dừng mọi tiến trình train còn sót (dùng khi đã Restart kernel mà train vẫn chạy ngầm và chiếm GPU)."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -match 'pipeline.det.(train_|export_)' } | "
          "ForEach-Object { $_.ProcessId }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()
    for pid in out:
        _kill_tree(pid)
    print(f"Đã dừng {len(out)} tiến trình train." if out else "Không có tiến trình train nào đang chạy.")


def run(py, args, backend=None, imgsz=None):
    """Chạy `py args...` tại gốc dự án, in log theo từng dòng. Bấm nút Interrupt của notebook để dừng.
    backend: 'torch' (GPU) hoặc 'tensorflow' (CPU); None = để mặc định của script.
    imgsz: kích thước input detection, ví dụ "160" hoặc "320x240" (rộng x cao) -> biến môi trường EDGE_IMGSZ
    của tiến trình con. None = không đặt (script dùng 160), xoá cả giá trị còn sót trong os.environ của kernel."""
    assert Path(py).exists(), f"Chưa có môi trường: {py}"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "TF_CPP_MIN_LOG_LEVEL": "2"}
    if backend:
        env["KERAS_BACKEND"] = backend
    env.pop("EDGE_IMGSZ", None)
    if imgsz:
        env["EDGE_IMGSZ"] = str(imgsz)
    cmd = [str(py), *[str(x) for x in args]]
    print(f"> [EDGE_IMGSZ={env.get('EDGE_IMGSZ', '160 (mặc định)')}]", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    # Đọc log ở luồng phụ: trên Windows, đọc pipe trực tiếp ở luồng chính sẽ chặn nút Interrupt của notebook.
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(l) for l in p.stdout] + [q.put(None)], daemon=True).start()
    try:
        while True:
            try:
                line = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                break
            print(line, end="", flush=True)
        code = p.wait()
    except KeyboardInterrupt:
        _kill_tree(p.pid)
        print("\nĐã dừng theo yêu cầu. Bản tốt nhất tới lúc này (nếu có) vẫn nằm trong thư mục run.")
        return False
    finally:
        if p.poll() is None:
            _kill_tree(p.pid)
    print(f"\nXong sau {(time.time() - t0) / 60:.1f} phút, mã thoát {code}")
    if code:
        raise RuntimeError(f"Lệnh lỗi (mã thoát {code}), xem log phía trên")
    return True


def check_gpu():
    """In tên GPU mà PyTorch thấy. Không thấy GPU thì train detection sẽ rất chậm."""
    run(PY_TORCH, ["-c", "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() "
                         "else 'KHONG THAY GPU'); print('torch', torch.__version__)"])


def show_json(path):
    """In nội dung một file json kết quả (đường dẫn tính từ gốc dự án)."""
    f = ROOT / path
    if not f.exists():
        print(f"Chưa có {path}")
        return None
    d = json.load(open(f, encoding="utf-8"))
    print(json.dumps(d, indent=1, ensure_ascii=False))
    return d


def show_log(run_dir, last=10):
    """In mAP50 theo epoch của một run detection (đọc log.json)."""
    f = ROOT / run_dir / "log.json"
    if not f.exists():
        print(f"Chưa có {run_dir}/log.json")
        return
    rows = [r for r in json.load(open(f)) if "map50" in r]
    for r in rows[-last:]:
        print(f"epoch {r['epoch']:>3}  loss {r['loss']:.4f}  mAP50 {r['map50']:.4f}")
    if rows:
        b = max(rows, key=lambda r: r["map50"])
        print(f"Tốt nhất: mAP50 {b['map50']:.4f} ở epoch {b['epoch']}")


def wait_for(path, poll=60):
    """Chờ tới khi file xuất hiện (ví dụ summary.json của run đang chạy ở notebook khác) rồi mới đi tiếp."""
    f = ROOT / path
    t0, k = time.time(), 0
    while not f.exists():
        if k % 10 == 0:
            print(f"[{time.strftime('%H:%M')}] chờ {path} ... ({(time.time() - t0) / 60:.0f} phút)", flush=True)
        k += 1
        time.sleep(poll)
    print(f"[{time.strftime('%H:%M')}] đã có {path}", flush=True)
    time.sleep(20)                                   # chờ tiến trình kia thoát hẳn, trả GPU


def compare_logs(runs, epochs=(5, 10, 15, 20, 30, 60, 120)):
    """Bảng mAP50 val theo epoch của nhiều run (đọc log.json), để so các thí nghiệm với nhau."""
    print(f"{'run':<28}" + "".join(f"{'ep' + str(e):>8}" for e in epochs) + f"{'best':>8}{'INT8':>8}")
    for r in runs:
        f = ROOT / r / "log.json"
        if not f.exists():
            print(f"{r:<28}  (chưa có log)")
            continue
        m = {x["epoch"]: x["map50"] for x in json.load(open(f)) if "map50" in x}
        s = ROOT / r / "summary.json"
        q = json.load(open(s)).get("val_map50_int8") if s.exists() else None
        print(f"{r:<28}" + "".join(f"{m[e]:>8.4f}" if e in m else f"{'-':>8}" for e in epochs)
              + (f"{max(m.values()):>8.4f}" if m else f"{'-':>8}") + (f"{q:>8.4f}" if q is not None else f"{'-':>8}"))


def backup(path):
    """Sao lưu file (nếu đang có) trước khi ghi đè; trả về đường dẫn bản sao."""
    f = ROOT / path
    if not f.exists():
        return None
    dst = f.with_name(f"{f.stem}_backup_{time.strftime('%Y%m%d_%H%M%S')}{f.suffix}")
    shutil.copyfile(f, dst)
    print(f"Đã sao lưu {path} -> {dst.name}")
    return dst
