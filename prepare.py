from pathlib import Path
import json

documents_dir = Path("documents")
chunks = []
chunk_size = 180
overlap = 30

for file_path in sorted(documents_dir.glob("*.txt")):
    text = file_path.read_text(encoding="utf-8")
    words = text.split()

    start = 0
    while start < len(words):
        part = words[start:start + chunk_size]
        if not part:
            break

        chunks.append({
            "id": f"chunk_{len(chunks) + 1:03}",
            "source": file_path.name,
            "text": " ".join(part)
        })
        start += chunk_size - overlap

Path("results/chunks.json").write_text(
    json.dumps(chunks, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(f"Створено фрагментів: {len(chunks)}")
for chunk in chunks:
    print(chunk["id"], "→", chunk["source"])
