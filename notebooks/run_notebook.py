"""Chạy lần lượt các ô code của một notebook trong terminal (không cần Jupyter), log in thẳng ra màn hình.

Dùng để train ngầm trên server trong tmux / nohup: mất kết nối SSH hay đóng trình duyệt cũng không dừng train.
  python notebooks/run_notebook.py notebooks/train_viec16_server.ipynb
  python notebooks/run_notebook.py notebooks/train_viec16_server.ipynb --from 4     # chạy tiếp từ ô code thứ 4
  python notebooks/run_notebook.py notebooks/train_viec16_server.ipynb --list       # xem danh sách ô code
Ô code đánh số từ 1 theo thứ tự trong notebook. Mọi ô chạy chung một không gian biến (như một kernel), thư mục làm việc
là thư mục chứa notebook. Chỉ dùng thư viện chuẩn của Python.
"""
import argparse, json, os, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--from", dest="start", type=int, default=1, help="bắt đầu từ ô code thứ N (các ô trước vẫn chạy "
                    "nếu là ô cấu hình/chuẩn bị, xem --setup)")
    ap.add_argument("--setup", default="1,2", help="ô code luôn chạy dù --from lớn hơn (cấu hình + chuẩn bị); '' = không")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    nb_path = Path(a.notebook).resolve()
    cells = [c for c in json.load(open(nb_path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]
    if a.list:
        for i, s in enumerate(src, 1):
            first = next((l for l in s.splitlines() if l.strip() and not l.strip().startswith("#")), "")
            print(f"{i:>3}: {first[:100]}")
        return
    setup = {int(x) for x in a.setup.split(",") if x.strip()}
    os.chdir(nb_path.parent)
    sys.path.insert(0, str(nb_path.parent))
    g = {"__name__": "__main__"}
    t_all = time.time()
    for i, s in enumerate(src, 1):
        if i < a.start and i not in setup:
            continue
        print(f"\n{'=' * 20} Ô code {i}/{len(src)}  ({time.strftime('%H:%M:%S')}) {'=' * 20}", flush=True)
        t0 = time.time()
        exec(compile(s, f"{nb_path.name}[ô {i}]", "exec"), g)
        print(f"---- xong ô {i} sau {(time.time() - t0) / 60:.1f} phút", flush=True)
    print(f"\nXONG TOÀN BỘ sau {(time.time() - t_all) / 3600:.2f} giờ ({time.strftime('%Y-%m-%d %H:%M:%S')})", flush=True)


if __name__ == "__main__":
    main()
