# Pinecone Airflow Pipeline

## Overview
This project implements an end-to-end data pipeline using Airflow and Pinecone.

## Steps
1. Download Medium dataset
2. Preprocess data (create metadata)
3. Generate input file for Pinecone
4. Create Pinecone index
5. Generate embeddings using sentence-transformers
6. Ingest embeddings into Pinecone
7. Run semantic search

## Technologies Used
- Apache Airflow
- Pinecone
- Sentence Transformers
- Docker

## DAG Workflow
download_data → preprocess_data → generate_input_file → create_pinecone_index → embed_and_upsert → search_pinecone
