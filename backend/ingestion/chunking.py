"""Token-measured recursive chunking with source references."""

from hashlib import sha256

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.schemas import Citation, RetrievedChunk, SourceDocument


def split_document(document: SourceDocument, splitter: RecursiveCharacterTextSplitter) -> list[RetrievedChunk]:
    metadata = document.metadata
    chunks: list[RetrievedChunk] = []
    for block in document.blocks:
        for text in splitter.split_text(block.text):
            passage = len(chunks) + 1
            chunk_key = f"{metadata.document_id}:{passage}"
            citation = Citation(
                chunk_id=sha256(chunk_key.encode()).hexdigest(),
                document_id=metadata.document_id,
                title=metadata.title,
                version=metadata.version.label,
                page=block.page,
                section=block.section,
                passage=passage,
                source_url=metadata.source_url,
            )
            chunks.append(RetrievedChunk(text=text, citation=citation))
    return chunks
