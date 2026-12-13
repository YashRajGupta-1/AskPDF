# one settings place: all numbers and rules live here, nowhere else

# chunking rules: (max words in document, chunk size to use)
CHUNK_SIZES = [
    (1000, 150),
    (5000, 250),
    (float("inf"), 350),
]

OVERLAP_FRACTION = 0.2  # overlap is 20% of chunk size

K = 8  # final chunks sent to the llm

RRF_K = 60  # softens rank gaps in rrf fusion

SMALL_DOC_CHUNKS = 20  # small doc: take all chunks as the pool
MEDIUM_POOL = 20  # medium doc: pool of 20
LARGE_DOC_CHUNKS = 100  # over this many chunks, use the large pool
LARGE_POOL = 50  # big doc: pool of 50

RERANKER_MODEL = "BAAI/bge-reranker-base"