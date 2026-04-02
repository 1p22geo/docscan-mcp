from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from tqdm import tqdm

from config import EMBED_MODEL_ID, COLLECTION_NAME, DB_PATH


embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)


def get_existing_vectorstore():
    return Milvus(
        embedding_function=embedding,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": DB_PATH},
        index_params={"index_type": "FLAT"},
    )


def create_vectorstore(docs, batch_size=100):
    vectorstore = None

    # Embed and index in batches to show progress
    for i in tqdm(range(0, len(docs), batch_size), desc="Embedding and indexing"):
        batch = docs[i : i + batch_size]
        if vectorstore is None:
            vectorstore = Milvus.from_documents(
                documents=batch,
                embedding=embedding,
                collection_name=COLLECTION_NAME,
                connection_args={"uri": DB_PATH},
                index_params={"index_type": "FLAT"},
                drop_old=True,
            )
        else:
            vectorstore.add_documents(batch)

    return vectorstore
