from pydantic import BaseModel, Field
from typing import List, Optional, Any, Dict
from datetime import date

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


class Analytics_Deal(BaseModel):
    order_id: Optional[str] = None
    product_name: Optional[str] = None
    revenue_inr: Optional[float] = None
    deal_notes: Optional[str] = None
    region: Optional[str] = None
    customer_segment: Optional[str] = None
    distance: Optional[float] = None
    order_date: Optional[str] = None

class RAG_Analytics_Filters(BaseModel):
    product_name: Optional[str] = Field(None, description = "Filter deals by product_name. Ex: Laptop")
    start_date: Optional[date] = Field(None, description = "Filter deals by date >= Order_date.")
    end_date: Optional[date] = Field(None, description = "Filter deals by date <= Order_date.")

class RAG_Analytics_Request(BaseModel):
    question: str = Field(..., description = "Natural language question about past deals")
    intent: str = Field("max_revenue_deal", description = "Type of analytics to run for supporting max deal")
    filters: Optional[RAG_Analytics_Filters] = None
    top_k: int = Field(20, description = "How many matching candidate deals to fetch from Semantic search before aggregation")

class RAG_Analytics_Response(BaseModel):
    question: str
    intent: str
    answer_text: str
    metric_value: Optional[float] = None
    best_deal: Optional[Analytics_Deal] = None
    candidates_considered: int

class AgentRequest(BaseModel):
    query: str = Field(..., description="User natural language query")
    dry_run: Optional[bool] = Field(
        False, description="If true, run agent without executing tools"
    )
    persist_trace: Optional[bool] = Field(
        False, description="If true, persist reasoning trace"
    )
 
class PlanOnlyRequest(BaseModel):
    query: str = Field(..., description="User query for planning only")
 
class AgentResponse(BaseModel):
    ok: bool = None 
    stage: Optional[str] = None 
    plan: Optional[List[Dict[str,Any]]] = None 
    explain: Optional[str] = None 
    trace: Optional[List[Dict[str,Any]]] = None 
    answer: Optional[str] = None 
    error: Optional[str] = None