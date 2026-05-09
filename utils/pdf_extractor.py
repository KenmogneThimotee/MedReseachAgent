import fitz
import pdfplumber
from typing import List, Tuple


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF file"""
    text = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
            text += "\n"

    return text


def extract_images_from_pdf(pdf_path: str, output_dir: str = "images") -> List[str]:
    """Extract images from PDF file"""
    import os

    os.makedirs(output_dir, exist_ok=True)

    images = []
    doc = fitz.open(pdf_path)

    for page_num in range(len(doc)):
        page = doc[page_num]
        image_list = page.get_images()

        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]

            image_path = os.path.join(
                output_dir, f"page_{page_num}_img_{img_index}.png"
            )
            with open(image_path, "wb") as f:
                f.write(image_bytes)
            images.append(image_path)

    return images


def process_pdf_corpus(pdf_paths: List[str]) -> List[dict]:
    """Process multiple PDFs and return paper data"""
    papers = []

    for pdf_path in pdf_paths:
        text = extract_text_from_pdf(pdf_path)
        images = extract_images_from_pdf(pdf_path)

        papers.append({"id": pdf_path, "text": text, "images": images})

    return papers


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        text = extract_text_from_pdf(sys.argv[1])
        print(f"Extracted {len(text)} characters")
