"""Extract text and known metadata from supported source documents."""

import re
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import fitz
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError

from backend.schemas import Category, DocumentMetadata, PolicyVersion, SourceBlock, SourceDocument

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*$")


def markdown_blocks(text: str) -> list[SourceBlock]:
    blocks: list[SourceBlock] = []
    headings: list[tuple[int, str]] = []
    lines: list[str] = []
    fence: str | None = None

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            section = " / ".join(title for _, title in headings) or None
            blocks.append(SourceBlock(text=body, section=section))
        lines.clear()

    for line in text.splitlines():
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~"):
            if fence == marker:
                fence = None
            elif fence is None:
                fence = marker
            lines.append(line)
            continue
        match = _HEADING.match(line) if fence is None else None
        if match:
            flush()
            level = len(match[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, match[2]))
        lines.append(line)
    flush()
    return blocks


def build_document(
    *,
    title: str,
    category: Category,
    policy_id: str,
    source_name: str,
    source_bytes: bytes,
    blocks: list[SourceBlock],
    version: PolicyVersion,
    source_url: str | None = None,
    revision: str | None = None,
) -> SourceDocument:
    if not blocks:
        raise ValueError("No extractable text was found in the document")
    digest = sha256(source_bytes).hexdigest()
    identity = "\0".join((policy_id, version.model_dump_json(), digest))
    metadata = DocumentMetadata(
        document_id=sha256(identity.encode()).hexdigest(),
        policy_id=policy_id,
        title=title,
        category=category,
        source_name=source_name,
        source_url=source_url,
        content_digest=digest,
        dataset_revision=revision,
        version=version,
    )
    return SourceDocument(metadata=metadata, blocks=blocks)


def read_snapshot(path: Path, root: Path, revision: str) -> SourceDocument:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    relative = path.relative_to(root)
    category = Category(relative.parts[0])
    family = "/".join(relative.parts[1:-1])
    header, delimiter, body = text.partition("\n---\n")
    if not delimiter:
        header, body = "", text
    else:
        # Normalize the line endings used by the dataset header.
        body = body.lstrip("\n")
    title_match = re.search(r"^#\s+(.+)$", header or text, re.MULTILINE)
    source_match = re.search(r"^Source:[ \t]+(https?://\S+)\s*$", header, re.MULTILINE)
    version_match = re.search(r"^Version:[ \t]+([^\n]+)", header, re.MULTILINE)
    label = version_match[1].strip() if version_match else None
    snapshot_date = None
    if label:
        try:
            snapshot_date = date.fromisoformat(label)
        except ValueError:
            pass
    return build_document(
        title=title_match[1].strip() if title_match else path.stem,
        category=category,
        policy_id=f"{category}/{family}",
        source_name=relative.as_posix(),
        source_bytes=raw,
        blocks=markdown_blocks(body),
        version=PolicyVersion(label=label, snapshot_date=snapshot_date),
        source_url=source_match[1] if source_match else None,
        revision=revision,
    )


def _read_pdf(content: bytes) -> list[SourceBlock]:
    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError("Password-protected PDFs are not supported")
            return [
                SourceBlock(text=text, page=index)
                for index, page in enumerate(pdf, start=1)
                if (text := page.get_text(sort=True).strip())
            ]
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError("The PDF could not be read") from exc


def _read_docx(content: bytes) -> list[SourceBlock]:
    try:
        with ZipFile(BytesIO(content)) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > 50 * 1024 * 1024:
                raise ValueError("The expanded DOCX is too large")
        document = Document(BytesIO(content))
        lines: list[str] = []
        for element in document.iter_inner_content():
            if isinstance(element, Paragraph):
                style = element.style.name if element.style else ""
                heading = re.fullmatch(r"Heading ([1-6])", style)
                prefix = "#" * int(heading[1]) + " " if heading else ""
                if element.text.strip():
                    lines.append(prefix + element.text)
            elif isinstance(element, Table):
                lines.extend(" | ".join(cell.text for cell in row.cells) for row in element.rows)
        return markdown_blocks("\n\n".join(lines))
    except (BadZipFile, KeyError, PackageNotFoundError, XMLSyntaxError) as exc:
        raise ValueError("The DOCX could not be read") from exc


def read_upload(
    filename: str,
    content: bytes,
    category: Category,
    title: str | None,
    version: PolicyVersion,
    max_bytes: int,
) -> SourceDocument:
    if not content or len(content) > max_bytes:
        raise ValueError("Upload size must be within the configured limit")
    path = Path(filename.replace("\\", "/"))
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        blocks = _read_pdf(content)
    elif suffix == ".docx":
        blocks = _read_docx(content)
    elif suffix in {".txt", ".md", ".markdown"}:
        text = content.decode("utf-8-sig")
        if "\0" in text:
            raise ValueError("Text uploads must contain UTF-8 text")
        blocks = markdown_blocks(text) if suffix != ".txt" else (
            [SourceBlock(text=text)] if text.strip() else []
        )
    else:
        raise ValueError("Upload a PDF, DOCX, TXT or Markdown document")
    title = title.strip() if title else path.stem
    normalized_title = " ".join(title.casefold().split())
    if not normalized_title:
        raise ValueError("Provide a document title")
    return build_document(
        title=title,
        category=category,
        policy_id=f"{category}/upload/{sha256(normalized_title.encode()).hexdigest()[:20]}",
        source_name=path.name,
        source_bytes=content,
        blocks=blocks,
        version=version,
    )
