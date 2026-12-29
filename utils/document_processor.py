
import os
import re

import pymupdf
from docx import Document as DocxDocument
from docx.table import Table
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
                        "content": text.strip(),
                        "section": None,
                        "heading_level": None
                    })
        finally:
            document.close()

    elif extension == ".docx":
        document = DocxDocument(file_path)

        content = []
        current_section = None
        current_heading_level = None

        for block in document.iter_inner_content():
            if isinstance(block, Table):
                for row in block.rows:
                    text = " | ".join(
                        cell.text.strip() for cell in row.cells
                    )

                    if text.strip():
                        content.append({
                            "text": text,
                            "section": current_section,
                            "heading_level": current_heading_level
                        })
                continue

            paragraph = block
            text = paragraph.text.strip()

            if not text:
                continue

            style_name = paragraph.style.name if paragraph.style else ""

            heading_match = re.fullmatch(
                r"Heading\s+(\d+)",
                style_name,
                re.IGNORECASE
            )

            if heading_match:
                current_section = text
                current_heading_level = int(heading_match.group(1))

            content.append({
                "text": text,
                "section": current_section,
                "heading_level": current_heading_level
            })

        if content:
            pages.append({
                "page": 1,
                "content": "\n".join(item["text"] for item in content),
                "section": None,
                "heading_level": None,
                "elements": content
            })

    elif extension == ".pptx":
        presentation = Presentation(file_path)

        for index, slide in enumerate(presentation.slides, 1):
            content = []
            title = None

            if slide.shapes.title:
                title = slide.shapes.title.text.strip() or None

            for shape in slide.shapes:
                if shape.has_text_frame and shape.text.strip():
                    text = shape.text.strip()

                    if text != title:
                        content.append(text)

                if shape.has_table:
                    for row in shape.table.rows:
                        content.append(
                            " | ".join(
                                cell.text.strip() for cell in row.cells
                            )
                        )

            text = "\n".join(content)

            if title or text.strip():
                pages.append({
                    "page": index,
                    "content": "\n".join(
                        part for part in [title, text] if part
                    ),
                    "section": title,
                    "heading_level": 1 if title else None
                })

    else:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        if text.strip():
            if extension == ".md":
                elements = []
                current_section = None
                current_heading_level = None

                for line in text.splitlines():
                    heading_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())

                    if heading_match:
                        current_heading_level = len(heading_match.group(1))
                        current_section = heading_match.group(2).strip()

                    if line.strip():
                        elements.append({
                            "text": line.strip(),
                            "section": current_section,
                            "heading_level": current_heading_level
                        })

                pages.append({
                    "page": 1,
                    "content": text.strip(),
                    "section": None,
                    "heading_level": None,
                    "elements": elements
                })
            else:
                pages.append({
                    "page": 1,
                    "content": text.strip(),
                    "section": None,
                    "heading_level": None
                })

    if not pages:
        raise ValueError("No extractable text found in document.")

    return pages
