"""Helpers for the self-contained HTML reports (train_report.html, inference_report.html).

Figures are rendered in memory and embedded in the page as base64 images, so a report is one file and
no .png files are written. Text is escaped unless it is wrapped in Raw / code().
"""

from __future__ import annotations

import base64
import html
import io
from datetime import datetime

CSS = """
body { font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 0; background: #f5f6f8; color: #1f2933; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 20px 60px; }
h1 { font-size: 1.6rem; margin: 0 0 4px; }
h2 { font-size: 1.2rem; margin: 32px 0 10px; padding-bottom: 6px; border-bottom: 2px solid #d9dee5; }
h3 { font-size: 1rem; margin: 22px 0 8px; }
.sub { color: #52606d; margin: 0 0 8px; font-size: 0.92rem; }
.note { color: #52606d; font-size: 0.88rem; }
table { border-collapse: collapse; width: 100%; background: #fff; font-size: 0.9rem; }
th, td { border: 1px solid #d9dee5; padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: #eaeef3; }
code { background: #eaeef3; padding: 1px 5px; border-radius: 3px; font-size: 0.85rem; word-break: break-all; }
ul.findings { list-style: none; padding: 0; margin: 0; }
ul.findings li { background: #fff; border: 1px solid #d9dee5; border-left-width: 5px; padding: 8px 12px; margin-bottom: 8px; font-size: 0.92rem; }
li.ok { border-left-color: #2f9e44; } li.warn { border-left-color: #e8590c; } li.info { border-left-color: #1c7ed6; }
.tag { display: inline-block; min-width: 52px; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; margin-right: 8px; }
li.ok .tag { color: #2f9e44; } li.warn .tag { color: #e8590c; } li.info .tag { color: #1c7ed6; }
figure { margin: 0 0 22px; background: #fff; border: 1px solid #d9dee5; padding: 10px; }
figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
figcaption { font-size: 0.88rem; color: #52606d; margin-top: 6px; }
"""


class Raw(str):
    """Text that is already HTML and must not be escaped."""


def code(text) -> Raw:
    return Raw(f"<code>{html.escape(str(text))}</code>")


def esc(value) -> str:
    return value if isinstance(value, Raw) else html.escape(str(value))


def fig_to_uri(fig, dpi: int = 110) -> str:
    """Render a matplotlib figure to an embeddable data URI and close it."""
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def table(header: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{esc(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def findings(items: list[tuple[str, str]]) -> str:
    labels = {"ok": "ok", "warn": "check", "info": "info"}
    if not items:
        return '<p class="note">Nothing to report yet.</p>'
    rows = "".join(f'<li class="{kind}"><span class="tag">{labels.get(kind, kind)}</span>{esc(text)}</li>' for kind, text in items)
    return f'<ul class="findings">{rows}</ul>'


def paragraph(text, note: bool = False) -> str:
    return f'<p class="{"note" if note else ""}">{esc(text)}</p>'


def bullet_list(items: list) -> str:
    return "<ul>" + "".join(f"<li>{esc(item)}</li>" for item in items) + "</ul>"


def figure(title: str, uri: str, caption: str = "") -> str:
    text = f"<figcaption>{esc(caption)}</figcaption>" if caption else ""
    return f'<h3>{esc(title)}</h3><figure><img alt="{html.escape(title, quote=True)}" src="{uri}">{text}</figure>'


def section(title: str, *parts: str) -> str:
    return f"<h2>{esc(title)}</h2>" + "".join(parts)


def page(title: str, subtitle: str, sections: list[str]) -> str:
    stamp = datetime.now().isoformat(timespec="seconds")
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>{esc(title)}</title>"
        f"<style>{CSS}</style></head><body><main><h1>{esc(title)}</h1>"
        f"<p class=\"sub\">{esc(subtitle)}</p><p class=\"sub\">Generated {stamp}</p>"
        + "".join(sections)
        + "</main></body></html>\n"
    )
