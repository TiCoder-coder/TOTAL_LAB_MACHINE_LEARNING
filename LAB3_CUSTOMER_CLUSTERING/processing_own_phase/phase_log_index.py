import json
from datetime import datetime
from pathlib import Path
from typing import Optional
from typing import Optional


def write_phase_log_index(
    log_dir: Optional[Path | str] = None,
) -> Path:
    if log_dir is None:
        _module_file = Path(__file__).resolve()
        _repo_root = _module_file.parent.parent
        log_dir = _repo_root / "output" / "logs"

    log_dir = Path(log_dir)
    phase_logs_dir = log_dir / "phase_logs"

    if not phase_logs_dir.exists():
        return phase_logs_dir / "_index.md"

    json_files = sorted(phase_logs_dir.glob("phase_*_log.json"))
    timestamp = datetime.now()

    md_lines = [
        "# Customer Clustering — Phase Log Index",
        "",
        f"**Tổng số phase log**: {len(json_files)}",
        f"**Cập nhật lúc**: `{timestamp.isoformat()}`",
        "",
        "---",
        "",
        "| # | Phase | Hypothesis | Final_K | Status | File log |",
        "|---|-------|------------|---------|--------|----------|",
    ]

    json_index = {
        "generated_at": timestamp.isoformat(),
        "total_phases": len(json_files),
        "phases": [],
    }

    for idx, json_file in enumerate(json_files, start=1):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue

        phase_id = data.get("phase_id", json_file.stem.replace("_log", ""))
        hypothesis = (data.get("hypothesis") or "").split("\n")[0][:120]
        conclusion = (data.get("conclusion") or "").split("\n")[0][:200]

        result = data.get("result", {})
        final_k = result.get("final_k") or result.get("FINAL_K") or "—"
        if isinstance(final_k, (int, float)):
            final_k = int(final_k) if not isinstance(final_k, float) else final_k

        md_lines.append(
            f"| {idx} | `{phase_id}` | {hypothesis} | {final_k} | OK | "
            f"[MD]({phase_id}_log.md) / [JSON]({phase_id}_log.json) |"
        )

        json_index["phases"].append({
            "phase_id": phase_id,
            "hypothesis": data.get("hypothesis"),
            "conclusion": data.get("conclusion"),
            "result": result,
        })

    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")
    md_lines.append("## Quy tắc ghi log")
    md_lines.append("")
    md_lines.append("- Mỗi phase có 1 file Markdown và 1 file JSON.")
    md_lines.append("- Cấu trúc 6 thành phần: Hypothesis, Configuration, Data & Setup, Result, Conclusion, Note & Insight.")
    md_lines.append("- Folder lưu trữ: `output/logs/phase_logs/`.")
    md_lines.append("- Phase logs được browse ở đây sau khi chạy xong pipeline.")

    md_index_file = phase_logs_dir / "_index.md"
    json_index_file = phase_logs_dir / "_index.json"

    md_index_file.write_text("\n".join(md_lines), encoding="utf-8")
    json_index_file.write_text(
        json.dumps(json_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return md_index_file
