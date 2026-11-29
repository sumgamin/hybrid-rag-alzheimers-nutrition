"""Parse PubMed Central full-text XML (JATS format) into clean paper sections.

Keeps: title, journal, year, DOI, abstract and body sections (with
sub-section headings). Drops: tables, figures, formulas, references and
non-scientific sections like funding or conflicts of interest.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field

# Elements whose content we never want in the text
SKIP_TAGS = {
    "table-wrap", "table", "fig", "disp-formula", "inline-formula",
    "supplementary-material", "ref-list", "fn-group", "graphic", "media",
    "alternatives",
}

# Sections that add noise rather than scientific content
SKIP_SECTION = re.compile(
    r"acknowledg|funding|conflict|competing interest|author.?s?.? contribution|"
    r"abbreviation|data availability|availability of data|supplementa|"
    r"ethics (approval|statement)|consent|declaration|disclosure",
    re.IGNORECASE,
)

SECTION_TYPES = [
    ("Introduction", re.compile(r"intro|background|rationale", re.I)),
    ("Methods", re.compile(r"method|material|design|participant|subject|population|statistic|procedure", re.I)),
    ("Results", re.compile(r"result|finding", re.I)),
    ("Discussion", re.compile(r"discussion", re.I)),
    ("Conclusion", re.compile(r"conclu|summary|implication", re.I)),
]


@dataclass
class Section:
    name: str          # heading as written in the paper
    section_type: str  # Abstract / Introduction / Methods / Results / Discussion / Conclusion / Other
    text: str


@dataclass
class Paper:
    pmcid: str
    title: str
    journal: str = ""
    year: int | None = None
    doi: str = ""
    sections: list[Section] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Paper":
        return Paper(**{**d, "sections": [Section(**s) for s in d["sections"]]})


def _local(tag) -> str:
    """Tag name without an XML namespace."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _text(el: ET.Element) -> str:
    """All visible text inside an element, skipping tables/figures/formulas."""
    parts: list[str] = []

    def walk(e: ET.Element) -> None:
        if e.text:
            parts.append(e.text)
        for child in e:
            if _local(child.tag) not in SKIP_TAGS:
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(el)
    return _clean("".join(parts))


def _collect(el: ET.Element, lines: list[str], depth: int) -> None:
    """Gather paragraphs in reading order; sub-section titles become lines."""
    for child in el:
        tag = _local(child.tag)
        if tag in SKIP_TAGS:
            continue
        if tag == "title":
            if depth > 0:  # depth 0 title is the section name itself
                title = _text(child)
                if title:
                    lines.append(title)
        elif tag == "p":
            text = _text(child)
            if text:
                lines.append(text)
        elif tag == "sec":
            if not SKIP_SECTION.search(_text(child.find("title")) if child.find("title") is not None else ""):
                _collect(child, lines, depth + 1)
        else:  # lists, boxed text, etc.
            _collect(child, lines, depth)


def section_type(name: str) -> str:
    for label, pattern in SECTION_TYPES:
        if pattern.search(name):
            return label
    return "Other"


def _find_text(root: ET.Element, path: str) -> str:
    el = root.find(path)
    return _text(el) if el is not None else ""


def parse_article(article: ET.Element) -> Paper | None:
    """Turn one <article> element into a Paper. Returns None if it has no full text."""
    meta = article.find("./front/article-meta")
    if meta is None:
        return None

    pmcid, doi = "", ""
    for aid in meta.findall("article-id"):
        kind = aid.get("pub-id-type", "")
        value = (aid.text or "").strip()
        if kind in ("pmc", "pmcid") and value:
            pmcid = value if value.upper().startswith("PMC") else f"PMC{value}"
        elif kind == "doi":
            doi = value
    if not pmcid:
        return None

    year = None
    for date in meta.findall("pub-date"):
        y = date.findtext("year")
        if y and y.strip().isdigit():
            year = int(y.strip())
            break

    paper = Paper(
        pmcid=pmcid,
        title=_find_text(meta, "./title-group/article-title"),
        journal=_find_text(article, "./front/journal-meta//journal-title"),
        year=year,
        doi=doi,
    )

    # Abstract (skip graphical/teaser abstracts)
    for abstract in meta.findall("abstract"):
        if abstract.get("abstract-type") in (None, "", "summary", "structured"):
            lines: list[str] = []
            _collect(abstract, lines, depth=1)  # depth 1: keep "Background:", "Methods:" headings
            if lines:
                paper.sections.append(Section("Abstract", "Abstract", "\n".join(lines)))
            break

    body = article.find("./body")
    if body is None:  # abstract-only record: no full text to use
        return None

    loose: list[str] = []  # paragraphs placed directly in <body>, outside any <sec>
    for child in body:
        tag = _local(child.tag)
        if tag == "sec":
            name = _find_text(child, "title") or "Untitled section"
            if SKIP_SECTION.search(name):
                continue
            lines = []
            _collect(child, lines, depth=0)
            if lines:
                paper.sections.append(Section(name, section_type(name), "\n".join(lines)))
        elif tag == "p":
            text = _text(child)
            if text:
                loose.append(text)
    if loose:
        paper.sections.append(Section("Body", "Other", "\n".join(loose)))

    has_body = any(s.section_type != "Abstract" for s in paper.sections)
    return paper if has_body else None


def parse_articleset(xml_bytes: bytes) -> list[tuple[Paper, bytes]]:
    """Parse an efetch response (one or more articles).

    Returns (paper, raw article XML) pairs for papers that have full text.
    """
    root = ET.fromstring(xml_bytes)
    articles = [root] if _local(root.tag) == "article" else root.findall(".//article")
    results = []
    for article in articles:
        paper = parse_article(article)
        if paper is not None:
            results.append((paper, ET.tostring(article, encoding="utf-8")))
    return results
