
from pathlib import Path
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


# 1. Load PDF and extract text

def load_pdf(file_path: str) -> list[Document]:

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError("PDF file not found.")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    documents = []

    with file_path.open("rb") as file:

        reader = PdfReader(file)

        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            text = (page.extract_text() or "").strip()

            if not text:
                continue

            document = Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "page": page_number
                }
            )

            documents.append(document)

    if not documents:
        raise ValueError(
            "No readable text found in the PDF."
        )

    return documents


# 2. Split documents into smaller chunks

def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[Document]:

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Invalid chunk size or overlap."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    # Add chunk identifiers

    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = index

    return chunks


# 3. Complete document processing pipeline

def process_pdf(file_path: str) -> list[Document]:

    documents = load_pdf(file_path)

    chunks = split_documents(documents)

    return chunks


# 4. Test document processing

if __name__ == "__main__":

    file_path = input(
        "Enter PDF file path: "
    ).strip().strip('"')

    try:

        documents = load_pdf(file_path)

        chunks = split_documents(documents)

        print("\nPDF processed successfully!")

        print("Pages containing text:", len(documents))

        print("Total chunks:", len(chunks))

        print("\nFirst chunk:")

        print(chunks[0].page_content)

        print("\nChunk metadata:")

        print(chunks[0].metadata)

    except Exception as error:

        print(f"Error: {error}")
