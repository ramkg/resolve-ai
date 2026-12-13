"""Structure-aware Markdown section chunker preserving heading paths and code blocks.

Splits Markdown documents along heading boundaries while never breaking inside
fenced code blocks (```...```). Each emitted chunk carries a breadcrumb heading
path (e.g. "checkout-api > Symptoms > SQLSTATE 53300") and deterministic chunk_id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from resolveai.schemas import DocumentInput

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FENCE_RE = re.compile(r"^\s*```")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    tenant_id: str
    doc_id: str
    doc_type: str
    service: str
    title: str
    heading_path: str
    chunk_index: int
    content: str
    metadata: dict[str, object] = field(default_factory=dict)


def _split_oversized_section(lines: list[str], max_chars: int) -> list[str]:
    """Split an oversized section while keeping fenced code blocks intact."""
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            blocks.append(text)
        buf.clear()

    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence and line.strip() == "":
            buf.append(line)
            if sum(len(x) + 1 for x in buf) >= max_chars:
                flush()
        else:
            buf.append(line)

    flush()
    return blocks or ["\n".join(lines).strip()]


def chunk_markdown_document(
    tenant_id: str,
    doc: DocumentInput,
    *,
    max_chunk_chars: int = 1200,
) -> list[DocumentChunk]:
    """Parse Markdown into heading-aware sections preserving code blocks intact."""
    lines = doc.content_markdown.replace("\r\n", "\n").split("\n")

    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []
    current_path = f"{doc.service} > {doc.title}"
    in_fence = False

    def commit_section() -> None:
        nonlocal current_lines
        body = [ln for ln in current_lines]
        non_empty = [ln for ln in body if ln.strip()]
        # Avoid emitting heading-only stub chunks (e.g. standalone `# Title` right before `## Section`)
        if non_empty and not (len(non_empty) == 1 and HEADING_RE.match(non_empty[0])):
            sections.append((current_path, body))
        current_lines = []

    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            match = HEADING_RE.match(line)
            if match:
                commit_section()
                level = len(match.group(1))
                heading_text = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                crumb = " > ".join(text for _, text in heading_stack)
                current_path = f"{doc.service} > {crumb}"
                current_lines = [line]
                continue

        current_lines.append(line)

    commit_section()

    chunks: list[DocumentChunk] = []
    chunk_index = 0
    for heading_path, sec_lines in sections:
        raw_text = "\n".join(sec_lines).strip()
        if not raw_text:
            continue
        pieces = (
            [raw_text]
            if len(raw_text) <= max_chunk_chars
            else _split_oversized_section(sec_lines, max_chunk_chars)
        )
        for piece in pieces:
            if not piece.strip():
                continue
            chunk_id = f"{doc.doc_id}::chunk_{chunk_index:02d}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    tenant_id=tenant_id,
                    doc_id=doc.doc_id,
                    doc_type=doc.doc_type,
                    service=doc.service,
                    title=doc.title,
                    heading_path=heading_path,
                    chunk_index=chunk_index,
                    content=piece,
                    metadata={
                        "updated_at": doc.updated_at.isoformat(),
                        "doc_type": doc.doc_type,
                        "service": doc.service,
                        "heading_path": heading_path,
                    },
                )
            )
            chunk_index += 1

    if not chunks:
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.doc_id}::chunk_00",
                tenant_id=tenant_id,
                doc_id=doc.doc_id,
                doc_type=doc.doc_type,
                service=doc.service,
                title=doc.title,
                heading_path=f"{doc.service} > {doc.title}",
                chunk_index=0,
                content=doc.content_markdown.strip(),
                metadata={"updated_at": doc.updated_at.isoformat()},
            )
        )

    return chunks
