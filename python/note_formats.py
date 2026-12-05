"""Extract PDF pages, HTML and Word chunks, and PowerPoint slide text."""

from html.parser import HTMLParser
from io import StringIO
import re

from docx import Document
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


CHUNK_WORDS = 200
OVERLAP_WORDS = 30
MIN_WORDS = 20


def chunk_page(text):
    words = text.split()
    for start in range(0, len(words), CHUNK_WORDS - OVERLAP_WORDS):
        end = min(start + CHUNK_WORDS, len(words))
        if end - start >= MIN_WORDS:
            yield " ".join(words[start:end])
        if end == len(words):
            break


def extract_pdf(path):
    with path.open("rb") as source:
        return [(i, "", (page.extract_text() or "").strip())
                for i, page in enumerate(PdfReader(source).pages, start=1)]


def section_chunks(sections):
    chunks = [(section, chunk) for section, text in sections for chunk in chunk_page(text)]
    return [(i, section, text) for i, (section, text) in enumerate(chunks, start=1)]


class NoteHTMLParser(HTMLParser):
    """Collect text and headings without navigation, scripts, or hidden elements."""

    headings = {f"h{i}" for i in range(1, 7)}
    ignore = {"head", "script", "style", "nav", "template", "noscript"}
    void = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "param", "source", "track", "wbr"}
    boundaries = {"article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "footer",
                  "header", "hr", "li", "main", "ol", "p", "pre", "section", "table", "td",
                  "th", "tr", "ul", "summary"}
    hidden_style = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b",
                              re.IGNORECASE)

    def __init__(self, hidden_selectors):
        super().__init__()
        self.hidden_selectors = hidden_selectors
        self.stack = []
        self.sections = []
        self.section = ""
        self.body = StringIO()
        self.heading = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        selectors = {tag, "#" + (attrs.get("id") or "")}
        selectors.update("." + value for value in (attrs.get("class") or "").split())
        hidden = ((self.stack and self.stack[-1][1]) or tag in self.ignore or
                  "hidden" in attrs or (attrs.get("aria-hidden") or "").lower() == "true" or
                  self.hidden_style.search(attrs.get("style") or "") or
                  bool(selectors & self.hidden_selectors))
        # Closed disclosure panels show their summary, with their body hidden.
        if self.stack and self.stack[-1][2] and tag != "summary":
            hidden = True
        if not hidden:
            if tag in self.headings:
                self.finish_heading()
                self.finish_section()
                self.heading = StringIO()
            elif tag in self.boundaries:
                self.handle_data(" ")
        if tag not in self.void:
            self.stack.append((tag, bool(hidden), tag == "details" and "open" not in attrs))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            name, hidden, _ = self.stack[index]
            if name == tag:
                del self.stack[index:]
                if not hidden:
                    if tag in self.headings:
                        self.finish_heading()
                    elif tag in self.boundaries:
                        self.handle_data(" ")
                break

    def handle_data(self, data):
        if self.stack and (self.stack[-1][1] or self.stack[-1][2]):
            return
        target = self.heading if self.heading is not None else self.body
        target.write(data)

    def finish_heading(self):
        if self.heading is not None:
            self.section = " ".join(self.heading.getvalue().split())
            self.body.write(self.section + " ")
            self.heading = None

    def finish_section(self):
        self.sections.append((self.section, self.body.getvalue()))
        self.body = StringIO()


def static_hidden_selectors(text):
    """Read unconditional embedded rules for simple tags, IDs, and classes."""
    hidden = set()
    for sheet in re.findall(r"<style\b[^>]*>(.*?)</style\s*>", text, re.I | re.S):
        sheet = re.sub(r"/\*.*?\*/", "", sheet, flags=re.S)
        start = depth = block = 0
        for brace in re.finditer(r"[{}]", sheet):
            if brace[0] == "{":
                if depth == 0:
                    block = brace.start()
                depth += 1
            elif depth:
                depth -= 1
                if depth == 0:
                    selectors = sheet[start:block].rsplit(";", 1)[-1]
                    if NoteHTMLParser.hidden_style.search(sheet[block + 1:brace.start()]):
                        hidden.update(s.strip() for s in selectors.split(",")
                                      if re.fullmatch(r"[.#]?[a-zA-Z_][\w-]*", s.strip()))
                    start = brace.end()
    return hidden


def extract_html(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    parser = NoteHTMLParser(static_hidden_selectors(text))
    parser.feed(text)
    parser.close()
    parser.finish_heading()
    parser.finish_section()
    return section_chunks(parser.sections)


def table_text(table):
    seen = set()
    for row in table.rows:
        for cell in row.cells:
            if cell._tc in seen:
                continue
            seen.add(cell._tc)
            for block in cell.iter_inner_content():
                if isinstance(block, Paragraph):
                    yield block.text
                else:
                    yield from table_text(block)


def extract_docx(path):
    sections, parts = [], []
    section = ""
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Paragraph):
            style = block.style
            name = style.name if style else ""
            if name == "Title" or name.startswith("Heading"):
                sections.append((section, " ".join(parts)))
                section = " ".join(block.text.split())
                parts = []
            parts.append(block.text)
        else:
            parts.extend(table_text(block))
    sections.append((section, " ".join(parts)))
    return section_chunks(sections)


def shape_text(shapes):
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from shape_text(shape.shapes)
        elif shape.has_text_frame:
            yield shape.text_frame.text
        elif shape.has_table:
            for cell in shape.table.iter_cells():
                if not cell.is_spanned:
                    yield cell.text


def extract_pptx(path):
    slides = []
    short_run = []
    for i, slide in enumerate(Presentation(str(path)).slides, start=1):
        title = slide.shapes.title
        section = " ".join(title.text.split()) if title is not None else ""
        parts = list(shape_text(slide.shapes))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame
            if notes is not None:
                parts.append(notes.text)
        text = " ".join(parts).strip()
        if len(text.split()) < MIN_WORDS:
            short_run.append((i, section, text))
            continue
        if short_run:
            start, heading, _ = short_run[0]
            slides.append((start, heading, " ".join(row[2] for row in short_run).strip()))
            short_run.clear()
        slides.append((i, section, text))
    if short_run:
        start, heading, _ = short_run[0]
        slides.append((start, heading, " ".join(row[2] for row in short_run).strip()))
    return slides


EXTRACTORS = {"pdf": extract_pdf, "html": extract_html, "htm": extract_html,
              "docx": extract_docx, "pptx": extract_pptx}
SUBJECT_MAP = {"1": "DSA"}
UNSUPPORTED = {"doc", "ppt"}
