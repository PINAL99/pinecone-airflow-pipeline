from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models import Variable
from datetime import datetime
import requests
import os
import pandas as pd
import ast
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer


def download_data():
    url = "https://s3-geospatial.s3.us-west-2.amazonaws.com/medium_data.csv"
    os.makedirs("/opt/airflow/data", exist_ok=True)

    response = requests.get(url)
    response.raise_for_status()

    with open("/opt/airflow/data/medium_data.csv", "wb") as f:
        f.write(response.content)

    print("Download completed")


def preprocess_data():
    input_path = "/opt/airflow/data/medium_data.csv"
    output_path = "/opt/airflow/data/processed_medium_data.csv"

    df = pd.read_csv(input_path)
    df = df.fillna("")

    df["metadata"] = df.apply(
        lambda row: {"title": f"{row['title']} {row['subtitle']}".strip()},
        axis=1
    )

    df.to_csv(output_path, index=False)

    print("Preprocessing completed")
    print(df[["id", "title", "subtitle", "metadata"]].head())


def generate_input_file():
    input_path = "/opt/airflow/data/processed_medium_data.csv"
    output_path = "/opt/airflow/data/pinecone_input.csv"

    df = pd.read_csv(input_path)
    df["id"] = df["id"].astype(str)

    df_input = df[["id", "metadata"]].copy()
    df_input.to_csv(output_path, index=False)

    print("Pinecone input file generated")
    print(df_input.head())


def create_pinecone_index():
    api_key = Variable.get("PINECONE_API_KEY")
    index_name = Variable.get("PINECONE_INDEX_NAME")

    pc = Pinecone(api_key=api_key)

    existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]

    if index_name not in existing_indexes:
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="dotproduct",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Index '{index_name}' created successfully")
    else:
        print(f"Index '{index_name}' already exists")


def embed_and_upsert():
    api_key = Variable.get("PINECONE_API_KEY")
    index_name = Variable.get("PINECONE_INDEX_NAME")

    input_path = "/opt/airflow/data/pinecone_input.csv"

    df = pd.read_csv(input_path)
    df["id"] = df["id"].astype(str)

    def parse_metadata(x):
        if isinstance(x, str):
            return ast.literal_eval(x)
        return x

    df["metadata"] = df["metadata"].apply(parse_metadata)

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    df["values"] = df["metadata"].apply(
        lambda x: model.encode(x["title"]).tolist()
    )

    print("Embeddings generated successfully")
    print(f"Vector length: {len(df['values'].iloc[0])}")

    df_upsert = df[["id", "values", "metadata"]].copy()

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    records = df_upsert.to_dict(orient="records")

    batch_size = 100
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        index.upsert(vectors=batch)
        print(f"Upserted batch {i // batch_size + 1}")

    print("Upsert completed successfully")
    print(df_upsert.head())


def search_pinecone():
    api_key = Variable.get("PINECONE_API_KEY")
    index_name = Variable.get("PINECONE_INDEX_NAME")

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    query_text = "what is ethics in AI"
    query_vector = model.encode(query_text).tolist()

    result = index.query(
        vector=query_vector,
        top_k=10,
        include_metadata=True,
        include_values=False
    )

    print(f"Query: {query_text}")
    print("Search completed successfully")
    print(result)


with DAG(
    dag_id="pinecone_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False
) as dag:

    download_task = PythonOperator(
        task_id="download_data",
        python_callable=download_data
    )

    preprocess_task = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data
    )

    generate_input_task = PythonOperator(
        task_id="generate_input_file",
        python_callable=generate_input_file
    )

    create_index_task = PythonOperator(
        task_id="create_pinecone_index",
        python_callable=create_pinecone_index
    )

    embed_upsert_task = PythonOperator(
        task_id="embed_and_upsert",
        python_callable=embed_and_upsert
    )

    search_task = PythonOperator(
        task_id="search_pinecone",
        python_callable=search_pinecone
    )

    download_task >> preprocess_task >> generate_input_task >> create_index_task >> embed_upsert_task >> search_task
