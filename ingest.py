
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json

# STEP 1: Read PDF
pdf_path = "documents/sample.pdf"
reader = PdfReader(pdf_path)

pages = []

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""

    if text.strip():
        pages.append({
            "text": text,
            "page": page_number
        })

print(f"Extracted {len(pages)} pages")


# STEP 2: Identify document sections
SECTION_HEADINGS = {
    "EDUCATION",
    "COURSEWORK / SKILLS",
    "EXPERIENCE",
    "PROJECTS",
    "TECHNICAL SKILLS",
    "EXTRACURRICULAR"
}

sections = []

for page in pages:
    current_section = "OTHER"
    current_lines = []

    for line in page["text"].splitlines():
        cleaned_line = line.strip()

        if cleaned_line.upper() in SECTION_HEADINGS:

            if current_lines:
                sections.append({
                    "section": current_section,
                    "text": "\n".join(current_lines),
                    "page": page["page"]
                })

            current_section = cleaned_line.upper()
            current_lines = []

        else:
            current_lines.append(line)

    if current_lines:
        sections.append({
            "section": current_section,
            "text": "\n".join(current_lines),
            "page": page["page"]
        })


# STEP 3: Split each section into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = []

for section in sections:

    section_text = (
        f"Section: {section['section']}\n"
        + section["text"]
    )

    section_chunks = splitter.split_text(section_text)

    for chunk in section_chunks:
        chunks.append({
            "text": chunk,
            "section": section["section"],
            "page": section["page"]
        })

if not chunks:
    raise ValueError("No text found in PDF.")

print(f"Created {len(chunks)} chunks")

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i} | Section: {chunk['section']}")
    print(chunk["text"][:150])


# STEP 4: Generate embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

vectors = np.array(embeddings, dtype="float32")

print("\nEmbedding shape:", vectors.shape)


# STEP 5: Store vectors in FAISS
dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(vectors)

faiss.write_index(index, "faiss.index")


# STEP 6: Store chunk information
with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("\nPDF successfully indexed!")
print(f"Total vectors stored: {index.ntotal}")
