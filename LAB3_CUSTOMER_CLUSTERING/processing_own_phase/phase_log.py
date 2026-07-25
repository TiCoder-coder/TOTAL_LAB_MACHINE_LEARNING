import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


def _normalize_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    return str(value)


def _format_dict_section(d: Mapping[str, Any]) -> str:
    if not d:
        return "_(không có)_"
    lines = []
    for key, value in d.items():
        if isinstance(value, (dict, list)) and value:
            nested = _format_dict_section(value) if isinstance(value, dict) else "\n  - " + "\n  - ".join(str(v) for v in value)
            lines.append(f"- **{key}**:\n  {nested}")
        else:
            lines.append(f"- **{key}**: `{value}`")
    return "\n".join(lines)


def write_phase_log(
    phase_id: str,
    hypothesis: str,
    configuration: Mapping[str, Any],
    data_setup: Mapping[str, Any],
    result: Mapping[str, Any],
    conclusion: str,
    insights: list[str] | None = None,
    log_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    if insights is None:
        insights = []
    if log_dir is None:
        _module_file = Path(__file__).resolve()
        _repo_root = _module_file.parent.parent
        log_dir = _repo_root / "output" / "logs"

    log_dir = Path(log_dir)
    phase_logs_dir = log_dir / "phase_logs"
    phase_logs_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now()

    normalized_config = _normalize_value(configuration)
    normalized_setup = _normalize_value(data_setup)
    normalized_result = _normalize_value(result)

    md_content = f"""# {phase_id} — Nhật ký thực nghiệm

**Mã phase**: `{phase_id}`
**Thời điểm ghi log**: `{timestamp.isoformat()}`

---

## 1. Hypothesis (Giả thuyết)

{hypothesis}

---

## 2. Configuration (Thiết lập thực nghiệm)

{_format_dict_section(normalized_config)}

---

## 3. Data & Setup (Dữ liệu & thiết lập)

{_format_dict_section(normalized_setup)}

---

## 4. Result (Kết quả)

{_format_dict_section(normalized_result)}

---

## 5. Conclusion (Kết luận)

{conclusion}

---

## 6. Note & Insight (Ghi chú & phát hiện)

{chr(10).join(f'- {insight}' for insight in insights) if insights else '_(không có)_'}

---

**File log tương ứng JSON**: `{phase_id}_log.json`
"""

    json_content = {
        "phase_id": phase_id,
        "created_at": timestamp.isoformat(),
        "hypothesis": hypothesis,
        "configuration": normalized_config,
        "data_setup": normalized_setup,
        "result": normalized_result,
        "conclusion": conclusion,
        "insights": list(insights),
    }

    md_file = phase_logs_dir / f"{phase_id}_log.md"
    json_file = phase_logs_dir / f"{phase_id}_log.json"

    md_file.write_text(md_content, encoding="utf-8")
    json_file.write_text(
        json.dumps(json_content, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return md_file, json_file


def display_phase_log_summary(
    log_dir: Path | str | None = None,
) -> None:
    try:
        from IPython.display import Markdown, display  # type: ignore
    except ImportError:
        return

    if log_dir is None:
        _module_file = Path(__file__).resolve()
        _repo_root = _module_file.parent.parent
        log_dir = _repo_root / "output" / "logs"

    log_dir = Path(log_dir)
    markdown_files = sorted(log_dir.glob("phase_logs/phase_*_log.md"))

    if not markdown_files:
        display(Markdown("> _(Chưa có phase log nào)_\n"))
        return

    for md_file in markdown_files:
        display(Markdown(md_file.read_text(encoding="utf-8")))
