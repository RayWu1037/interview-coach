"""读取简历（PDF/文本）、职位描述和补充笔记。"""
import re
from pathlib import Path

MAX_CHARS = 12000


def load_text(path) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        text = "\n".join((page.extract_text() or "") for page in PdfReader(str(p)).pages)
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)  # 去掉模板里的占位注释
    return text.strip()[:MAX_CHARS]


def load_profile(cfg, base: Path) -> dict:
    def resolve(key):
        v = cfg.get(key)
        return (base / v) if v else None

    return {
        "resume": load_text(resolve("resume")),
        "job": load_text(resolve("job")),
        "notes": load_text(resolve("notes")),
    }
