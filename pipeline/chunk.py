from pipeline.settings import CHUNK_SIZES, OVERLAP_FRACTION


# adaptive chunking: pick chunk size from the document's word count
def choose_chunk_size(total_words):
    for max_words, size in CHUNK_SIZES:
        if total_words < max_words:
            return size
    return CHUNK_SIZES[-1][1]


def chunk_pages(pages, size=None, overlap=None):
    """Split page dicts into overlapping word-chunks, each tagged with its page."""

    if size is None:
        total_words = sum(len(p["text"].split()) for p in pages)
        size = choose_chunk_size(total_words)
    if overlap is None:
        overlap = int(size * OVERLAP_FRACTION)
    min_words = size // 2

    chunks = []
    for p in pages:
        words = p["text"].split()
        step = size - overlap  # slide forward by step, so overlap words repeat
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + size])
            if len(piece.split()) < min_words:
                continue  # drop scraps: headers, footers, orphan lines
            chunks.append({
                "text": piece,
                "page": p["page"],      # traceability → citations later
                "chunk_id": len(chunks), # unique id → vector DB key later
            })
    return chunks