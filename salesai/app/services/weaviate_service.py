import weaviate
from weaviate.classes.config import Property, DataType, Configure
from weaviate.classes.query import MetadataQuery
from typing import List, Dict
 
from app.config import settings
from app.services.embedding_service import embed_text, embed_texts

import pandas as pd
 
def get_weaviate_client() -> weaviate.WeaviateClient:
 
    ## connect to weaviate cloud url and api_key from .env
    auth = weaviate.auth.AuthApiKey(api_key=settings.WEAVIATE_API_KEY)
    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=settings.WEAVIATE_URL,
        auth_credentials=auth,
        headers={}              # Not using server side modules, hence empty dict
    )
 
    return client
 
 
def ensure_salesdeal_Schema() -> None:
 
    ## create the sale deals collection in Weaviate if it does not exist
    wv_client = get_weaviate_client()
 
    existing_names = wv_client.collections.list_all()
 
    if "SalesDeal" in existing_names:
        return
   
    wv_client.collections.create(
        name = "SalesDeal",
        properties = [
            Property(name="orderId", data_type=DataType.TEXT),
            Property(name="orderDate", data_type=DataType.TEXT),
            Property(name="region", data_type=DataType.TEXT),
            Property(name="productCategory", data_type=DataType.TEXT),
            Property(name="productName", data_type=DataType.TEXT),
            Property(name="customerSegment", data_type=DataType.TEXT),
            Property(name="salesChannel", data_type=DataType.TEXT),
            Property(name="salesRep", data_type=DataType.TEXT),
            Property(name="unitsSold", data_type=DataType.INT),
            Property(name="discountPercent", data_type=DataType.NUMBER),
            Property(name="revenueInr", data_type=DataType.NUMBER),
            Property(name="dealNotes", data_type=DataType.TEXT),
        ],
        vectorizer_config = Configure.Vectorizer.none(),     # We provide vectors for ourselves and not using weaviate-based vectoriser
    )
 
## perform semantic search over the sales deal collection using openai embeddings
## args (query: querying natural lang text to search by meaning,top_k: how many results to return)
## returns: list of dict with deal properties and distance
# def semantic_search(query: str, top_k: int = 5) -> list[dict]:
#     """
#     Perform semantic search over the 'SalesDeal' collection.
 
#     - Uses OpenAI embeddings (text-embedding-3-small)
#     - Queries Weaviate Cloud with nearVector
#     - Safely handles cases where there are no results
#     """
#     # Make sure the collection exists
#     ensure_salesdeal_Schema()
 
#     client = get_weaviate_client()
#     collection = client.collections.get("SalesDeal")
 
#     # Get embedding for the query
#     query_vector = embed_text(query)
 
#     # Run the nearVector query
#     result = collection.query.near_vector(
#         near_vector=query_vector,
#         limit=top_k,
#         return_properties=[
#             "orderId",
#             "productName",
#             "revenueInr",
#             "dealNotes",
#             "region",
#             "customerSegment",
#         ],
#         include_vector=False,
#         return_metadata=["distance"],
#     )
 
#     hits: list[dict] = []
 
   
#     if result is None:
#         return hits
 
#     objs = getattr(result, "objects", None)
#     if not objs:
#         # No objects returned (empty result set)
#         return hits
 
   
#     for obj in objs:
#         props = getattr(obj, "properties", {}) or {}
#         additional = getattr(obj, "additional", {}) or {}
 
#         hits.append(
#             {
#                 "order_id": props.get("orderId"),
#                 "product_name": props.get("productName"),
#                 "revenue_inr": props.get("revenueInr"),
#                 "deal_notes": props.get("dealNotes"),
#                 "region": props.get("region"),
#                 "customer_segment": props.get("customerSegment"),
#                 "distance": obj.metadata["distance"]
#             }
#         )
 
#     return hits

def semantic_search(query: str, top_k: int = 5) -> List[Dict]:
    """
    Perform semantic search over the 'SalesDeal' collection using Weaviate v4.
 
    - Uses OpenAI embeddings (text-embedding-3-small)
    - Queries Weaviate Cloud with nearVector
    - Returns list of dicts with properties and distance
    """
    ensure_salesdeal_Schema()
 
    client = get_weaviate_client()
    collection = client.collections.get("SalesDeal")
 
    # 1) Get embedding for the query
    query_vector = embed_text(query)
 
    # 2) Run near_vector query
    #    In v4 we use return_metadata=MetadataQuery(distance=True)
    result = collection.query.near_vector(
        near_vector=query_vector,
        limit=top_k,
        return_properties=[
            "orderId",
            "productName",
            "revenueInr",
            "dealNotes",
            "region",
            "customerSegment",
        ],
        return_metadata=MetadataQuery(distance=True),
    )
 
    hits: List[Dict] = []
 
    # Safety: result or result.objects can be None/empty
    if result is None or not getattr(result, "objects", None):
        return hits
 
    for obj in result.objects:
        props = getattr(obj, "properties", {}) or {}
        meta = getattr(obj, "metadata", None)
 
        distance = getattr(meta, "distance", None) if meta is not None else None
 
        hits.append(
            {
                "order_id": props.get("orderId"),
                "product_name": props.get("productName"),
                "revenue_inr": props.get("revenueInr"),
                "deal_notes": props.get("dealNotes"),
                "region": props.get("region"),
                "customer_segment": props.get("customerSegment"),
                "distance": distance,
            }
        )
 
    return hits

#Index all sales deals from dataframe into sales deal collection in weaviate
#open ai embeddings for deal_notes column
#Insert objects in batches(64)
#args df:pandas DataFrame with sales data; batcsize:how many rows to embed.insert per batch
def index_sales_deals(df:pd.DataFrame, batchsize:int=64)->int:

    ensure_salesdeal_Schema()
    client = get_weaviate_client()
    collection = client.collections.get("SalesDeal")

    total_rows = len(df)
    start = 0
    inserted_count = 0

    while start < total_rows:
        end = min(start + batchsize, total_rows)
        chunk = df.iloc[start:end]

        #get lists of texts for embeddings
        texts = chunk["deal_notes"].astype(str).to_list()
        vectors = embed_texts(texts=texts)

        #for each row+ its embedding, insert into weaviate
        for(_, row), vector in zip(chunk.iterrows(), vectors):
            props = {
                "orderId": str(row["order_id"]),
                "orderDate": row["order_date"].strftime("%Y-%m-%d") if pd.notna(row["order_date"]) else "",
                "region": row["region"],
                "productCategory": row["product_category"],
                "productName": row["product_name"],
                "customerSegment": row["customer_segment"],
                "salesChannel": row["sales_channel"],
                "salesRep": row["sales_rep"],
                "unitsSold": int(row["units_sold"]),
                "discountPercent": float(row["discount_percent"]) if pd.notna(row["discount_percent"]) else 0.0,
                "revenueInr": float(row["revenue_inr"]) if pd.notna(row["revenue_inr"]) else 0.0,
                "dealNotes": row["deal_notes"],
            }

            collection.data.insert(properties=props, vector=vector)
            inserted_count+=1

        start=end

    return inserted_count
        

        


