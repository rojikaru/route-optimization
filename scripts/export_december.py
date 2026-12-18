"""Export an executed notebook as static, self-contained HTML."""

import argparse
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

POLICY = (
    '<meta http-equiv="Content-Security-Policy" '
    """content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">"""
)
CAPTIONS = (
    "Середня абсолютна похибка розкладу та медіанної оцінки за видами транспорту",
    "Схематична карта напрямків громадського транспорту Львова",
    "Чинні та змінені напрямки прикладу маршруту",
    "Зміни часу маршрутів та часу поїздки для одноетапних сценаріїв",
    "Порівняння недомінованих сценаріїв пошукових конфігурацій",
    "Динаміка медіани та міжквартильного розмаху гіпероб’єму за бюджетом",
)


class MediaCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = 0

    def handle_starttag(self, tag, attrs):
        at = dict(attrs)
        if tag in {"script", "iframe", "link", "object", "audio", "video", "source"}:
            raise ValueError(f"Unexpected external-resource element: {tag}")
        if tag == "img":
            if not at.get("src", "").startswith("data:image/"):
                raise ValueError("Notebook figure must be embedded")
            self.images += 1


def export(source, output):
    notebook = nbformat.read(source, as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not code or any(cell.execution_count is None for cell in code):
        raise ValueError("Execute the notebook before exporting it")
    if any(out.output_type == "error" for cell in code for out in cell.outputs):
        raise ValueError("Notebook execution contains errors")
    captions = iter(CAPTIONS)
    for cell in code:
        for out in cell.outputs:
            if "image/png" in out.get("data", {}):
                out.metadata.setdefault("image/png", {})["alt"] = next(
                    captions, "Рисунок результатів"
                )
    exporter = HTMLExporter(template_name="lab", exclude_input=True)
    page, _ = exporter.from_notebook_node(notebook)
    # Static figures and tables require no JavaScript. Strip the template's CDN
    # code as well as its inline loaders, then enforce the same policy in browsers.
    page = re.sub(r"<script\b[^>]*>.*?</script\s*>", "", page, flags=re.IGNORECASE | re.DOTALL)
    page = re.sub(r"<html\b[^>]*>", '<html lang="uk">', page, count=1)
    page = re.sub(
        r"<title>.*?</title>", f"<title>{escape('Оптимізація маршрутів Львова')}</title>", page
    )
    page = page.replace("<head>", "<head>\n" + POLICY, 1)
    inspector = MediaCheck()
    inspector.feed(page)
    if inspector.images < 4:
        raise ValueError(f"Expected at least four embedded results figures, got {inspector.images}")
    output.write_text(page, encoding="utf-8")
    print(f"{output}: {inspector.images} embedded figures, no external resources")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executed", type=Path)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    export(args.executed, args.html)
