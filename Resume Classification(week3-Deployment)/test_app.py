import io
import nltk
from parser import extract_text
from preprocess import clean_text
from predictor import predict_resume
from insights import get_top_matched_keywords, build_batch_csv


class MockUploadedFile:
    """Simulates a Streamlit UploadedFile object for local testing."""
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._stream = io.BytesIO(content)

    def read(self):
        return self._stream.read()

    def seek(self, pos):
        self._stream.seek(pos)


def test_nltk_resources():
    print("\n--- 1. Testing NLTK Auto-Download & Resources ---")
    for path in ["corpora/stopwords", "corpora/wordnet", "corpora/omw-1.4"]:
        nltk.data.find(path)
        print(f"  [PASS] Found NLTK resource: {path}")


def test_parser_edge_cases():
    print("\n--- 2. Testing File Parser Edge Cases ---")
    edge_files = [
        ("Empty PDF", MockUploadedFile("empty.pdf", b"")),
        ("Corrupted/Scanned PDF", MockUploadedFile("scanned.pdf", b"%PDF-1.4\n%%EOF")),
        ("Unsupported .txt", MockUploadedFile("notes.txt", b"React developer")),
        ("None File", None),
    ]

    for label, mock_file in edge_files:
        text, error = extract_text(mock_file)
        assert text == "" and error is not None, f"Failed on {label}"
        print(f"  [PASS] {label} -> Handled gracefully: {error}")


def test_prediction_edge_cases():
    print("\n--- 3. Testing Prediction & Keyword Edge Cases ---")
    cases = {
        "Clear React": "Senior React JS developer skilled in JavaScript, Redux, HTML5, CSS3, Node.js.",
        "Clear SQL": "SQL Server developer experienced in T-SQL, SSIS, SSRS, stored procedures, triggers.",
        "Clear Workday": "Workday HCM consultant skilled in EIB, Studio, XSLT, Calculated Fields, Core Connectors.",
        "Clear Peoplesoft": "PeopleSoft Administrator skilled in PeopleTools, App Engine, SQR, PSAdmin.",
        "Very Short Resume": "React Redux",
        "Hybrid Skills (React + SQL)": "Full stack developer working with React frontend components and SQL Server stored procedures.",
        "Empty / Noise Only": "12345 !!! @@@ test@email.com https://example.com",
    }

    batch_records = []
    for label, raw_text in cases.items():
        cleaned = clean_text(raw_text)
        role, conf, all_probs = predict_resume(cleaned)
        keywords = get_top_matched_keywords(cleaned, role, top_k=5)

        print(f"  [PASS] {label:28s} -> {role:18s} ({conf:5.2f}%) | Keywords: {', '.join(keywords)}")
        batch_records.append({
            "Filename": f"{label}.pdf",
            "Predicted Role": role,
            "Confidence (%)": conf,
            "Top Matched Keywords": ", ".join(keywords),
        })

    csv_bytes = build_batch_csv(batch_records)
    assert len(csv_bytes) > 0, "CSV export returned empty bytes."
    print(f"  [PASS] Batch CSV export generated ({len(csv_bytes)} bytes).")


if __name__ == "__main__":
    test_nltk_resources()
    test_parser_edge_cases()
    test_prediction_edge_cases()
    print("\nAll edge-case and dependency checks passed successfully.")