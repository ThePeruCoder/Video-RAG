
import os

import pymupdf
from docx import Document as DocxDocument
from pptx import Presentation


SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".txt", ".md"
}


def process_document(file_path: str) -> list[dict]:

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")

    extension = os.path.splitext(file_path)[1].lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document format: {extension}")

    pages = []

    if extension == ".pdf":
        document = pymupdf.open(file_path)

        try:
            for index, page in enumerate(document, 1):
                text = page.get_text("text")

                if text.strip():
                    pages.append({
                        "page": index,
                        "content": text.strip()
                    })
        finally:
            document.close()

    elif extension == ".docx":
        document = DocxDocument(file_path)

        content = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                content.append(paragraph.text.strip())

        for table in document.tables:
            for row in table.rows:
                content.append(
                    " | ".join(cell.text.strip() for cell in row.cells)
                )

        text = "\n".join(content)

        if text.strip():
            pages.append({
                "page": 1,
                "content": text.strip()
            })

    elif extension == ".pptx":
        presentation = Presentation(file_path)

        for index, slide in enumerate(presentation.slides, 1):
            content = []

            for shape in slide.shapes:
                if shape.has_text_frame and shape.text.strip():
                    content.append(shape.text.strip())

                if shape.has_table:
                    for row in shape.table.rows:
                        content.append(
                            " | ".join(
                                cell.text.strip()
                                for cell in row.cells
                            )
                        )

            text = "\n".join(content)

            if text.strip():
                pages.append({
                    "page": index,
                    "content": text.strip()
                })

    else:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        if text.strip():
            pages.append({
                "page": 1,
                "content": text.strip()
            })

    if not pages:
        raise ValueError("No extractable text found in document.")

    return pages
