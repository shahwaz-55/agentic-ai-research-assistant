import fitz

def extract_pdf_text(path: str) -> str:
    parts = []
    with fitz.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                parts.append(f"[Page {page_no}]\\n{text}")
    return "\\n\\n".join(parts)
