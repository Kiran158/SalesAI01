from pydantic import BaseModel, Field
from typing import List, Optional


class SemanticSearchRequest(BaseModel):
    query:str=Field(..., description="natural language text to search for similar deals")
    top_k:int=Field(5, description="no of similar results to return")

class SemanticSearchResults(BaseModel):
    order_id: Optional[str]
    product_name: Optional[str]
    revenue_inr: Optional[float]
    deal_notes: Optional[str]
    region: Optional[str]
    customer_segment: Optional[str]
    distance: Optional[float]


class SemanticSearchResponse(BaseModel):
    results:List[SemanticSearchResults]


#Schema for ML services
class DealPredictionRequest(BaseModel):
    units_sold:int
    discount_percent:float
    region:str
    product_category:str
    product_name:str
    customer_segment:str
    sales_channel:str
    sales_rep:str
    deal_notes:Optional[str] = Field(
        None,
        description="Optional free-text notes about the deal_notes used for context search"
    )
    top_k_context:int = Field(
        3, #top 3 deals
        description="How many similar deals to return from semantic search"
    )

class DealPredictResponse(BaseModel):
    predicted_revenue:float
    similar_deals:List[SemanticSearchResults]