# src/ingestion.py
from pathlib import Path
from typing import List, Dict
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter


def extract_and_chunk_pdf(path: str, chunk_size: int, chunk_overlap: int) -> Dict[str, List[str]]:
    """
    Extract text from a PDF (cropping header/footer) and split into chunks.

    Args:
        path (str): Path to the PDF file.
        chunk_size (int): Max characters per chunk.
        chunk_overlap (int): Overlap between chunks.

    Returns:
        Dict[str, List[str]]: Mapping of PDF path to its chunks.
    """
    with fitz.open(path) as doc:
        full_text = ""
        for page in doc:
            rect = page.rect
            page_height = rect.height
            page_width = rect.width

            header_height = page_height * 0.08
            footer_height = page_height * 0.06
            content_rect = fitz.Rect(0, header_height, page_width, page_height - footer_height)

            full_text += page.get_text("text", clip=content_rect)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", ", ", " ", ""]
    )
    chunks = splitter.split_text(full_text)
    return {path: chunks}


def extract_and_chunk_pdfs_in_folder(folder_path: str, chunk_size: int, chunk_overlap: int) -> Dict[str, List[str]]:
    """
    Process all PDFs in a folder into text chunks.

    Args:
        folder_path (str): Folder containing PDF files.
        chunk_size (int): Max characters per chunk.
        chunk_overlap (int): Overlap between chunks.

    Returns:
        Dict[str, List[str]]: Mapping of PDF filenames to chunks.
    """
    folder = Path(folder_path)
    pdf_files = list(folder.glob("*.pdf"))
    all_chunks = {}

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name}...")
        chunks = extract_and_chunk_pdf(str(pdf_path), chunk_size, chunk_overlap)
        all_chunks.update(chunks)

    return all_chunks


def ingest_folder(folder_path: str, extensions: List[str] = None) -> Dict[str, List[str]]:
    """
    Ingest all files in a folder matching given extensions.

    Args:
        folder_path (str): Folder path.
        extensions (List[str], optional): File extensions to process. Defaults to ['.pdf', '.htm', '.html'].

    Returns:
        Dict[str, List[str]]: Mapping of filenames to chunks.
    """
    if extensions is None:
        extensions = ['.pdf', '.htm', '.html']

    base = Path(folder_path)
    files = []
    for ext in extensions:
        files.extend(str(p) for p in base.glob(f"*{ext}"))

    if not files:
        print(f"No files found in {folder_path} with extensions {extensions}")
        return {}

    # At this point you can branch by file type (currently just PDFs processed)
    all_chunks = {}
    for file in files:
        if file.lower().endswith(".pdf"):
            all_chunks.update(extract_and_chunk_pdf(file, 500, 50))
        else:
            print(f"Skipping unsupported file: {file}")

    return all_chunks
