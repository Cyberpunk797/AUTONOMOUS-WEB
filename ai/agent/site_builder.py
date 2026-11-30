"""Plan, build, check and package a static site from a structured brief."""

from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
from io import BytesIO
from typing import TypedDict
from zipfile import ZIP_DEFLATED, ZipFile

from ai.agent.graph_runtime import END, StateGraph
from ai.agent.progress import track_node

PALETTES = {
    "ink": ("#191c24", "#262b37", "#f6f1e8", "#ffbf86"),
    "paper": ("#f9f4ea", "#efe5d1", "#282015", "#863d21"),
    "forest": ("#102820", "#1d3c30", "#f0f6e9", "#acf0ab"),
}


@dataclass(frozen=True)
class Site:
    html: str
    css: str
    archive: bytes


class BuildState(TypedDict, total=False):
    brief: str
    palette: str
    title: str
    intro: str
    sections: list[tuple[str, str]]
    html: str
    css: str
    checks: list[str]
    site: Site


def _plan(state: BuildState):
    # The first two lines name the site and introduce it. Each later line is
    # a heading and optional description separated by a vertical bar.
    lines = [line.strip() for line in state["brief"].splitlines() if line.strip()]
    if not 3 <= len(lines) <= 10:
        raise ValueError("Add a title, an introduction and one to eight section lines.")
    if len(lines[0]) > 90:
        raise ValueError("Use a title of 90 characters or fewer.")
    sections = []
    for line in lines[2:]:
        title, _, description = line.partition("|")
        if not title.strip() or len(title.strip()) > 90:
            raise ValueError("Each section needs a heading of 1–90 characters.")
        sections.append((title.strip(), description.strip()))
    return {"title": lines[0], "intro": lines[1], "sections": sections}


def _build(state: BuildState):
    title = escape(state["title"])
    links = []
    sections = []
    for index, (heading, description) in enumerate(state["sections"], start=1):
        section_id = f"section-{index}"
        links.append(f'<a href="#{section_id}">{escape(heading)}</a>')
        paragraph = f"<p>{escape(description)}</p>" if description else ""
        sections.append(f'<section id="{section_id}"><h2>{escape(heading)}</h2>{paragraph}</section>')
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <nav aria-label="Page sections">{''.join(links)}</nav>
  <main>
    <header><h1>{title}</h1><p>{escape(state["intro"])}</p></header>
    <div class="sections">{''.join(sections)}</div>
  </main>
  <footer>{title}</footer>
</body>
</html>
"""
    background, surface, text, accent = PALETTES[state["palette"]]
    css = f""":root {{ --bg: {background}; --panel: {surface}; --text: {text}; --accent: {accent}; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--text); font: 1rem/1.6 system-ui, sans-serif; overflow-wrap: anywhere; }}
nav, main, footer {{ width: min(70rem, 90%); margin: auto; }}
nav {{ display: flex; flex-wrap: wrap; gap: .75rem 1.5rem; padding: 1.25rem 0; }}
a {{ color: var(--accent); text-underline-offset: .25em; }}
header {{ padding: clamp(2rem, 8vw, 7rem) 0; }}
h1 {{ font: 500 clamp(2.6rem, 7vw, 6rem)/1 Georgia, serif; letter-spacing: -.04em; margin: 0 0 1.25rem; }}
header p {{ max-width: 58ch; font-size: 1.15rem; }}
.sections {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 18rem), 1fr)); gap: 1rem; }}
section {{ padding: clamp(1.25rem, 4vw, 2rem); background: var(--panel); border-top: 3px solid var(--accent); }}
h2 {{ margin: 0; font-size: 1.25rem; }}
section p {{ margin-bottom: 0; }}
footer {{ padding: 2rem 0; }}
"""
    return {"html": html, "css": css}


class _PageChecks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.headings = 0
        self.ids = set()
        self.targets = set()
        self.stylesheet = False
        self.viewport = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "h1":
            self.headings += 1
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "a" and (href := attrs.get("href", "")).startswith("#"):
            self.targets.add(href[1:])
        if tag == "link" and attrs.get("href") == "styles.css":
            self.stylesheet = True
        if tag == "meta" and attrs.get("name") == "viewport":
            self.viewport = True


def _verify(state: BuildState):
    page = _PageChecks()
    page.feed(state["html"])
    page.close()
    if page.headings != 1 or page.ids != page.targets or len(page.ids) != len(state["sections"]):
        raise RuntimeError("Generated headings or section links did not pass validation.")
    if not page.viewport or not page.stylesheet or not state["css"]:
        raise RuntimeError("Generated page is missing its viewport or stylesheet.")
    return {"checks": ["One main heading", "All section links resolve", "Viewport and stylesheet present"]}


def _deliver(state: BuildState):
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("index.html", state["html"])
        archive.writestr("styles.css", state["css"])
    return {"site": Site(state["html"], state["css"], buffer.getvalue())}


def build_site(brief, palette="ink", *, progress=None):
    if not isinstance(brief, str) or len(brief) > 6000:
        raise ValueError("Use a brief of up to 6,000 characters.")
    if not isinstance(palette, str) or palette not in PALETTES:
        raise ValueError("Choose an available color palette.")
    stages = (("plan", _plan), ("build", _build), ("verify", _verify), ("deliver", _deliver))
    graph = StateGraph(BuildState)
    for name, node in stages:
        graph.add_node(name, track_node(name, node, progress))
    graph.set_entry_point("plan")
    for (first, _), (second, _) in zip(stages, stages[1:]):
        graph.add_edge(first, second)
    graph.add_edge("deliver", END)
    return graph.compile().invoke({"brief": brief, "palette": palette})
