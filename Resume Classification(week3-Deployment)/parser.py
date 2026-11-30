import io
import pymupdf
from docx import Document

def extract_text(uploaded_file):
    """Extract raw text from a Streamlit UploadedFile (.pdf or .docx)."""
    filename = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()
    text = ""

    try:
        if filename.endswith(".pdf"):
            with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf:
                for page in pdf:
                    text += page.get_text("text") + " "
            text = text.replace("\n", " ").strip()

        elif filename.endswith(".docx"):
            doc = Document(io.BytesIO(raw_bytes))
            text = " ".join(p.text for p in doc.paragraphs if p.text.strip())

        else:
            return "", "Unsupported file format. Please upload a .pdf or .docx file."

    except Exception as e:
        return "", f"Error reading file: {e}"

    if not text.strip():
        return "", "No readable text found (the file may be empty or a scanned image PDF)."

    return text, None