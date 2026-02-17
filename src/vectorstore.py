from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_milvus import Milvus

from config import EMBED_MODEL_ID, COLLECTION_NAME, DB_PATH


embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)


def get_existing_vectorstore():
    return Milvus(
        embedding_function=embedding,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": DB_PATH},
        index_params={"index_type": "FLAT"},
    )


def create_vectorstore(docs):
    return Milvus.from_documents(
        documents=docs,
        embedding=embedding,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": DB_PATH},
        index_params={"index_type": "FLAT"},
        drop_old=True,
    )
