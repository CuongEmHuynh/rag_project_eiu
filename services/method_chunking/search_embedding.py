
from qdrant_client import QdrantClient,models
from sentence_transformers import SentenceTransformer

MODEL_EMBEDDING="BAAI/bge-m3"

SERVERQDRANT="http://14.225.210.182:6333"

client= QdrantClient(url=SERVERQDRANT)

model = SentenceTransformer(
    MODEL_EMBEDDING
)

def embedding_search(collection_name: str, query: str, top_k: int=5):
    query_vector = model.encode(query, normalize_embeddings=True)
    search_result = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        limit=top_k
    )
    return search_result

def main():
    query ="các quyết định của sinh viên Lương Quân Vương"
    collection_name="rag__sahc__bge_m3__dynamic__r001"
    results = embedding_search(collection_name, query, top_k=5)
    for result in results:
        print("result",result)

if __name__ == "__main__":
    main()
