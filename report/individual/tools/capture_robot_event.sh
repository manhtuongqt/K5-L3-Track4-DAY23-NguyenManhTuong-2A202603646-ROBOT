#!/usr/bin/env bash
# Chụp HTML viewer đã tạo; chỉ sửa bản copy trong scratchpad và ghi ảnh báo cáo.
# Cần chạy trong môi trường cho phép Chrome khởi động (socket/shutdown).
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
SCRATCH_DIR=/tmp/claude-1000/s/876576022574/scratchpad
VIEW_COPY="$SCRATCH_DIR/robot_event_view.html"
IMAGE_DIR="$REPO_ROOT/report/individual/img"
mkdir -p "$IMAGE_DIR" "$SCRATCH_DIR/chrome-tmp"

PYTHONDONTWRITEBYTECODE=1 "$REPO_ROOT/.venv/bin/python" - "$REPO_ROOT" "$VIEW_COPY" <<'PY'
from pathlib import Path
import sys

root, dest = map(Path, sys.argv[1:])
source = root / 'src/robot/results/view_tuning0_normal.html'
html = source.read_text(encoding='utf-8')
patch = '''<script>
function frameFromHash() {
  const match = location.hash.match(/^#k=(\\d+)$/);
  if (match) { const k = Math.min(+T.max, Math.max(0, +match[1])); T.value = k; draw(k); }
}
addEventListener('hashchange', frameFromHash);
frameFromHash();
</script>'''
dest.write_text(html.replace('</body>', patch + '</body>'), encoding='utf-8')
PY

# Sự kiện diagnose: seed 208899, 37.7 s, person 25, #26 -> #37,
# gap_frames=2, turning=False, lookalike=True. Khung trước/sau: 375 và 378.
for stage in before after; do
    if [[ "$stage" == before ]]; then frame=375; else frame=378; fi
    TMPDIR="$SCRATCH_DIR/chrome-tmp" \
    XDG_CACHE_HOME="$SCRATCH_DIR/chrome-cache" \
    XDG_CONFIG_HOME="$SCRATCH_DIR/chrome-config" \
    google-chrome --headless=new --disable-gpu --disable-dev-shm-usage \
        --no-first-run --no-default-browser-check \
        --user-data-dir="$SCRATCH_DIR/report-chrome-$stage" \
        --window-size=1420,640 --virtual-time-budget=1500 \
        --screenshot="$IMAGE_DIR/robot_event_$stage.png" \
        "file://$VIEW_COPY#k=$frame" \
        > "$SCRATCH_DIR/report-chrome-$stage.log" 2>&1
done

"$REPO_ROOT/.venv/bin/python" - "$IMAGE_DIR" <<'PY'
from pathlib import Path
import struct
import sys

for stage in ('before', 'after'):
    path = Path(sys.argv[1]) / f'robot_event_{stage}.png'
    data = path.read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n', f'Không phải PNG: {path}'
    size = struct.unpack('>II', data[16:24])
    assert size == (1420, 640), (path, size)
    assert len(data) < 500_000, f'Ảnh cần nén thêm: {path}, {len(data)} bytes'
    print(f'{path}: {size[0]}x{size[1]}, {len(data)} bytes')
PY
