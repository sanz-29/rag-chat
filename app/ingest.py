from pathlib import Path
import hashlib
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from app.config import settings

def load_docs(folder: Path):
    docs = []
    for p in folder.rglob("*"):
        if p.suffix.lower() == ".pdf":
            reader = PdfReader(str(p))
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"text": text, "source": p.name, "page": i + 1})
        elif p.suffix.lower() in {".md", ".txt"}:
            docs.append({"text": p.read_text(encoding="utf-8"),
                         "source": p.name, "page": 1})
    return docs

def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    out, seen = [], set()
    for d in docs:
        for c in splitter.split_text(d["text"]):
            h = hashlib.md5(c.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out.append({"text": c, "source": d["source"], "page": d["page"]})
    return out

def embed_and_store(chunks):
    model = SentenceTransformer(settings.embed_model)
    vectors = model.encode([c["text"] for c in chunks],
                           normalize_embeddings=True)
    client = chromadb.PersistentClient(path=settings.chroma_dir)
    col = client.get_or_create_collection(settings.collection)
    col.add(
        ids=[f"id{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    return len(chunks)

def run():
    docs = load_docs(Path(settings.data_dir))
    chunks = chunk_docs(docs)
    n = embed_and_store(chunks)
    print(f"Ingested {len(docs)} pages → {n} chunks")

if __name__ == "__main__":
    run()