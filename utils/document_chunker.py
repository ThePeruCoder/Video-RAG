
import re


def _split_long_sentence(sentence: str, chunk_size: int) -> list[str]:
    """Split sentences exceeding chunk size at word boundaries."""
    words = sentence.split()
    parts = []
    current = ""

    for word in words:
        if len(word) > chunk_size:
            if current:
                parts.append(current)
                current = ""

            for start in range(0, len(word), chunk_size):
                parts.append(word[start:start + chunk_size])
            continue

        candidate = f"{current} {word}".strip()

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = word

    if current:
        parts.append(current)

    return parts


def _get_units(page: dict, chunk_size: int) -> list[dict]:
    """Extract text units while preserving section metadata."""
    elements = page.get("elements")

    if elements:
        units = []

        for element in elements:
            text = element["text"].strip()

            if not text:
                continue

            sentences = re.split(r"(?<=[.!?])\s+", text)

            for sentence in sentences:
                sentence = sentence.strip()

                if sentence:
                    for part in _split_long_sentence(sentence, chunk_size):
                        units.append({
                            "text": part,
                            "section": element.get("section"),
                            "heading_level": element.get("heading_level")
                        })

        return units

    units = []

    paragraphs = re.split(r"\n\s*\n", page["content"].strip())

    for paragraph in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())

        for sentence in sentences:
            sentence = sentence.strip()

            if sentence:
                for part in _split_long_sentence(sentence, chunk_size):
                    units.append({
                        "text": part,
                        "section": page.get("section"),
                        "heading_level": page.get("heading_level")
                    })

    return units


def _build_chunks(
    units: list[dict],
    chunk_size: int,
    overlap: int
) -> list[dict]:
    """Build chunks without crossing section boundaries."""
    chunks = []
    start = 0

    while start < len(units):
        current = []
        current_length = 0
        end = start

        section = units[start]["section"]
        heading_level = units[start]["heading_level"]

        while end < len(units):
            unit = units[end]

            # Keep each chunk within one section.
            if (
                unit["section"] != section
                or unit["heading_level"] != heading_level
            ):
                break

            separator_length = 1 if current else 0
            candidate_length = (
                current_length
                + separator_length
                + len(unit["text"])
            )

            if candidate_length > chunk_size:
                break

            current.append(unit)
            current_length = candidate_length
            end += 1

        if not current:
            raise ValueError("Unable to create a valid document chunk.")

        chunks.append({
            "content": " ".join(unit["text"] for unit in current),
            "section": section,
            "heading_level": heading_level
        })

        if end >= len(units):
            break

        # If the next unit belongs to another section, don't overlap.
        if (
            units[end]["section"] != section
            or units[end]["heading_level"] != heading_level
        ):
            start = end
            continue

        overlap_start = end
        overlap_length = 0

        for index in range(end - 1, start - 1, -1):
            separator_length = 1 if overlap_length else 0
            candidate_length = (
                overlap_length
                + separator_length
                + len(units[index]["text"])
            )

            if candidate_length > overlap:
                break

            overlap_length = candidate_length
            overlap_start = index

        start = overlap_start if overlap_start < end else end

    return chunks


def chunk_document(
    pages: list[dict],
    document_name: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    parent_chunk_size: int = 3000,
    parent_overlap: int = 300
) -> dict:

    if chunk_size <= 0 or parent_chunk_size <= 0:
        raise ValueError("Chunk sizes must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Child overlap must be non-negative and smaller than chunk size."
        )

    if parent_overlap < 0 or parent_overlap >= parent_chunk_size:
        raise ValueError(
            "Parent overlap must be non-negative and smaller than parent chunk size."
        )

    if parent_chunk_size < chunk_size:
        raise ValueError(
            "Parent chunk size must be greater than or equal to child chunk size."
        )

    parents = []
    children = []

    for page in pages:
        units = _get_units(page, parent_chunk_size)

        if not units:
            continue

        # Split units into section groups before creating parents.
        section_groups = []
        current_group = []

        for unit in units:
            if current_group and (
                unit["section"] != current_group[0]["section"]
                or unit["heading_level"] != current_group[0]["heading_level"]
            ):
                section_groups.append(current_group)
                current_group = []

            current_group.append(unit)

        if current_group:
            section_groups.append(current_group)

        for group in section_groups:
            parent_chunks = _build_chunks(
                group,
                parent_chunk_size,
                parent_overlap
            )

            for parent_chunk in parent_chunks:
                parent_index = len(parents)

                parent = {
                    "parent_index": parent_index,
                    "content": parent_chunk["content"],
                    "document_name": document_name,
                    "page": page["page"],
                    "section": parent_chunk["section"],
                    "heading_level": parent_chunk["heading_level"]
                }

                parents.append(parent)

                # Split this parent into smaller child chunks.
                child_units = [
                    {
                        "text": sentence,
                        "section": parent["section"],
                        "heading_level": parent["heading_level"]
                    }
                    for sentence in re.split(
                        r"(?<=[.!?])\s+",
                        parent["content"]
                    )
                    if sentence.strip()
                    for sentence in [sentence.strip()]
                ]

                child_chunks = _build_chunks(
                    child_units,
                    chunk_size,
                    overlap
                )

                for child_chunk in child_chunks:
                    children.append({
                        "content": child_chunk["content"],
                        "document_name": document_name,
                        "page": page["page"],
                        "section": child_chunk["section"],
                        "heading_level": child_chunk["heading_level"],
                        "parent_index": parent_index
                    })

    return {
        "parents": parents,
        "children": children
    }
