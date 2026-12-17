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


def load_profile(cfg, base: Path, errors: dict | None = None) -> dict:
    """单个文件读不了（比如 PDF 损坏）不会抛异常：该项返回空串，原因写进 errors[key]。"""
    def resolve(key):
        v = cfg.get(key)
        return (base / v) if v else None

    out = {}
    for key in ("resume", "job", "notes"):
        try:
            out[key] = load_text(resolve(key))
        except Exception as e:
            out[key] = ""
            if errors is not None:
                errors[key] = f"{cfg.get(key)}: {type(e).__name__}: {e}"
    return out
