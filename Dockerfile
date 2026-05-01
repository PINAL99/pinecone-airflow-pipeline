FROM apache/airflow:2.10.1

USER airflow

RUN pip install --no-cache-dir \
    dbt-core==1.11.7 \
    dbt-common==1.37.3 \
    dbt-adapters==1.22.10 \
    dbt-snowflake==1.11.3 \
    sentence-transformers==3.1.1 \
    pinecone==5.3.1
