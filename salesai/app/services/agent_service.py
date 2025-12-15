 
import json # here we are using json to write or read json text from llm
import logging # logging the errors and debugging info
import openai
 
from typing import Any,Dict,List,Optional
from pydantic import BaseModel # http based stuff
from openai import OpenAI
 
from app.config import settings
from app.services.ml_service import predict_revenue
from app.services.weaviate_service import semantic_search
 
logger = logging.getLogger(__name__) # allows us to print errors to logs
client =  OpenAI( api_key=settings.OPENAI_API_KEY)
 
# Agent planner (LLM)
 
# this tells GPT by reading the user question, think about what tools needs to be used and generate a json plan and no english explanations. the plan is to choose b/w preditct revenue and semantic search and sometimes both. Planner becomes the brain and chooses
PLANNER_PROMPT = f"""
You are the **Planner Agent** for a Sales AI system.
 
Your job is to read the user's question and decide:
- which tools to use
- in what order
- with what arguments
 
You MUST return ONLY valid JSON.
Do NOT include any explanation outside JSON.
Do NOT include markdown.
Do NOT include commentary.
 
--------------------------------------------------
USER QUESTION:
{{user_query}}
--------------------------------------------------
 
AVAILABLE TOOLS:
 
1) predict_revenue(payload)
   Purpose:
     Predict the expected revenue for a new sales deal.
 
   Required fields:
     - units_sold (number)
     - discount_percent (number)
     - product_name (string)
 
   Optional fields:
     - region (string)
     - product_category (string)
     - customer_segment (string)
     - sales_channel (string)
     - sales_rep (string)
 
2) semantic_search(query, top_k)
   Purpose:
     Retrieve similar historical deals using semantic similarity.
 
   Fields:
     - query (string)  → text describing the deal
     - top_k (number)  → how many similar records to return
 
--------------------------------------------------
WHAT YOU MUST DO:
 
1. Understand the user question.
2. Decide which tool(s) are required.
3. Decide the correct order of execution.
4. Output ONLY JSON in the exact format below.
 
--------------------------------------------------
OUTPUT FORMAT (STRICT):
 
{{
  "plan": [
    {{
      "tool": "semantic_search",
      "args": {{
        "query": "...",
        "top_k": 20
      }}
    }},
    {{
      "tool": "predict_revenue",
      "args": {{
        "units_sold": 10,
        "discount_percent": 5,
        "product_name": "Laptop"
      }}
    }}
  ],
  "explain": "Short one-line explanation of why this plan was chosen"
}}
 
--------------------------------------------------
RULES:
 
- If the question is about **finding past deals**, use semantic_search.
- If the question is about **predicting revenue**, use predict_revenue.
- If the question needs **context + prediction**, ALWAYS:
    1) semantic_search FIRST
    2) predict_revenue SECOND
- If a value is missing and optional, omit it.
- NEVER invent data.
- NEVER return text outside JSON.
"""
 
 
SYNTH_PROMPT ='''
    You are a summarizer for a sales agent system.
   
    user query : {user_query}
    tool trace (JSON) : {trace}
   
    Produce a short bullet style answer:
        - Use exact numbers and order id's from tool results
        - If a tool failed, mention the failure
        - Be concise and factual
 
 
'''
 
# this is used to sent prompt + user questins to GPT
# the function accepts the user question
# it calls GPT by taking input with two messages - > System Instructions and User with the actual question
def plan_with_LLM(user_query: str):
    """
    Planner Agent:
    - Reads user query
    - Decides which tools to call
    - Returns a strict JSON plan
 
    ALWAYS returns:
      {
        "ok": True,
        "data": {...}
      }
    or
      {
        "ok": False,
        "error": "...",
        "raw": optional
      }
    """
 
    # Insert user query into planner prompt safely
    prompt = PLANNER_PROMPT.replace("{user_query}", user_query)
 
    # -----------------------------
    # 1️⃣ Call OpenAI Planner
    # -----------------------------
    try:
        response = client.responses.create(
            model="gpt-4o-mini",   # safer & more widely available
            input=prompt,          # send FULL instructions as system content
            max_output_tokens=500,
            temperature=0.0
        )
    except Exception as e:
        logger.exception("Planner LLM call failed")
        return {
            "ok": False,
            "error": f"OpenAI call failed: {e}"
        }
 
    # -----------------------------
    # 2️⃣ Extract raw text output
    # -----------------------------
    text_output = getattr(response, "output_text", None)
 
    if not text_output:
        return {
            "ok": False,
            "error": "Planner returned no text output",
            "raw": response
        }
 
    # -----------------------------
    # 3️⃣ Parse JSON strictly
    # -----------------------------
    try:
        parsed = json.loads(text_output)
    except Exception:
        logger.exception("Planner returned invalid JSON")
        return {
            "ok": False,
            "error": "Planner returned invalid JSON",
            "raw": text_output
        }
 
    # -----------------------------
    # 4️⃣ Validate expected structure
    # -----------------------------
    if not isinstance(parsed, dict) or "plan" not in parsed:
        return {
            "ok": False,
            "error": "Planner JSON missing required 'plan' key",
            "raw": parsed
        }
 
    # -----------------------------
    # 5️⃣ Success
    # -----------------------------
    return {
        "ok": True,
        "data": parsed
    }
def tool_predict_revenue(args: Dict[str,Any]) -> Dict[str,Any]:
    # validate args to call your ml predict revenue and return a structured result
    # required fields for predection
    required =["units_sold","discount_percent","product_name"]
 
    # make sure all required fields exist
 
    for r in required:
        if r not in args:
            return {
                "ok": False,
                "error" : f"missing required field in predict revenue : {r}"
            }
       
    # build payload for the ML model
    payload = {
        "units_sold": args["units_sold"],
        "discount_percent": args["discount_percent"],
        "product_name": args["product_name"],
        "region": args.get("region", "NA"),
        "product_category": args.get("product_category", "Unknown"),
        "customer_segment": args.get("customer_segment", "NA"),
        "sales_channel": args.get("sales_channel", "NA"),
        "sales_rep": args.get("sales_rep", "AutoAgent")
    }
 
    try:
        # call your ML predection function
        predicted = predict_revenue(payload)
 
        return{
            "ok": True,
            "predicted_revenue" :  float(predicted),
            "payload" : payload
        }
    except Exception as e:
        logger.exception("predict_revenue tool failed")
        return {
            "ok" : False,
            "error" : str(e)
        }
   
 
# validate the args, call the symentic search and then return the hits or error
def tool_symentic_search(args: Dict[str,Any])-> Dict[str,Any]:
   
    query = args.get("query") or args.get("question") or ""
 
    if not query:
        return {
            "ok": False,
            "error" : "Symentic search requires a query"
        }
   
    try:
        top_k= int(args.get("top_k",20))
 
    except Exception as e :
        top_k = 20 # default top_k planner,if the planner dis not specify
 
    try:
        hits = semantic_search(query=query, top_k=top_k)
        return {
            "ok" : True,
            "query" : query,
            "top_k" : top_k,
            "hits" : hits
        }
    except Exception as e:
        logger.exception(f"Symentic search tool failed : {e}")
        return {
            "ok" : False
        }
   
 
# Execute plan
def execute_plan_old(plan: List[Dict[str, Any]]) -> List[Dict[str,Any]]:
    # goes through each step in the plan produced by the LLM [ gpt 4.1 mini SDK] and runs the correct tool (semantic_search, predict_revenue)
    # and finally returns a list of trace steps showing what happened
 
    trace: List[Dict[str,Any]]=[]
 
    # trace is a list that will stroe every action the agent takes
    # example : 1 trace item { "tool" : "predict_revenue" , "args": {...}}
 
    # loop through the plan of list
    # The planner gives a JSON like:
        # [
        #   { "tool": "semantic_search", "args": {...} },
        #   { "tool": "predict_revenue", "args": {...} }
        # ]
        # So "step" will be one of these dicts each time
   
    for step in plan:
        tool_name = step.get("tool") # extract the tool name from this step , it can be symentic_search or predict_revenue and store them in entry of result{} -> number or revenue_inr
        args = step.get("args",{}) or {} # extract the arguments from this tool where in if the arguments are missing , default it to empyt object to avoid errors
 
        entry ={ # we are preparing a trace record of what we are about to run and then we will fill the result after calling the correct tool
            "tool" : tool_name,
            "args" : args,
            "result" : None
        }
 
        if tool_name == predict_revenue:
            entry["result"]= tool_predict_revenue(args=args)
        elif tool_name== semantic_search:
            entry["result"]= tool_symentic_search(args=args)
        else: # if the planner outputs a toolname that we dont recognize, handle safely
            entry["result"]= {
                "ok": False,
                "error" :f" Unknown tool : { tool_name}"
            }
       
        trace.append(entry) # now trace contains a full log of what happened , STEP1 -> symentic_search whith result x, STEP2 -> predict_revenue with result of y
 
    return trace
 
def execute_plan(plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Executes the planner-generated plan step by step.
    Uses wrapper tools that validate arguments properly.
    """
 
    # -----------------------------
    # 1️⃣ Tool registry (USE WRAPPERS)
    # -----------------------------
    TOOL_REGISTRY = {
        "semantic_search": tool_symentic_search,
        "predict_revenue": tool_predict_revenue
    }
 
    trace: List[Dict[str, Any]] = []
 
    # -----------------------------
    # 2️⃣ Execute each step
    # -----------------------------
    for step in plan:
        tool_name = step.get("tool")
        args = step.get("args", {}) or {}
 
        entry = {
            "tool": tool_name,
            "args": args,
            "result": None
        }
 
        # -----------------------------
        # 3️⃣ Validate tool
        # -----------------------------
        if tool_name not in TOOL_REGISTRY:
            entry["result"] = {
                "ok": False,
                "error": f"Unknown tool: {tool_name}"
            }
            trace.append(entry)
            continue
 
        tool_fn = TOOL_REGISTRY[tool_name]
 
        # -----------------------------
        # 4️⃣ Call tool safely (PASS args AS DICT)
        # -----------------------------
        try:
            entry["result"] = tool_fn(args)
        except Exception as e:
            logger.exception(f"Tool {tool_name} execution failed")
            entry["result"] = {
                "ok": False,
                "error": str(e)
            }
 
        trace.append(entry)
 
    return trace
 
 
# turn the tool execution trace into a nice user facing answer using the llm
def synthesize_answer(user_query: str, trace: List[Dict[str, Any]]) -> str:
    """
    Uses the LLM to convert tool execution trace into a clean,
    human-readable final answer.
    """
 
    # Convert Python trace (list/dict) into readable JSON text
    trace_text = json.dumps(trace, indent=2)
 
    # Safely build synthesis prompt (NO .format pitfalls)
    prompt_text = SYNTH_PROMPT.replace("{user_query}", user_query)\
                              .replace("{trace}", trace_text)
 
    # -----------------------------
    # 1️⃣ Call OpenAI Synthesizer
    # -----------------------------
    try:
        response = client.responses.create(
            model="gpt-4o-mini",   # safest supported model
            input=prompt_text,     # simple string input
            max_output_tokens=300,
            temperature=0.0
        )
    except Exception as e:
        logger.exception("Synthesis LLM call failed")
        return f"Synthesis failed: {e}"
 
    # -----------------------------
    # 2️⃣ Extract final text output
    # -----------------------------
    text_out = getattr(response, "output_text", None)
 
    if text_out:
        return text_out.strip()
 
    # -----------------------------
    # 3️⃣ Fallback (rare)
    # -----------------------------
    try:
        out_blocks = getattr(response, "output", None) or response.output
        parts = []
 
        for block in out_blocks:
            if isinstance(block, dict):
                for c in block.get("content", []):
                    if isinstance(c, dict) and "text" in c:
                        parts.append(c["text"])
            elif isinstance(block, str):
                parts.append(block)
 
        if parts:
            return "\n".join(parts).strip()
 
    except Exception:
        logger.exception("Failed to parse synthesis response")
 
    return "Synthesis failed: no valid text output"
 
 
# top level agent runner that orchestrates the full flow :
# Step 1.  Ask the LLM to Plan [gpt 4.1 mini] which tools to call
# Step 2. Optianlly returns the plan only [ which is the dry_run]
# Step 3 : Executes the paln step by step
# Step 4 : Syntesizes a final answer from executiont trace
# returns a dict contaning success flag, plan , trace , explanation and the final answer
def agent_run (user_query : str, dry_run: bool=False)-> Dict[str,Any]:
    plan_result = plan_with_LLM(user_query=user_query)
 
    # if the planner api call failes , return a clear error object and stop
    if not plan_result.get("ok"):
        return {
            "ok" : False,
            "stage" : "Planning",
            "error" : plan_result.get("error"),
            "raw_planner_response": plan_result.get("raw")
        }
   
    #extracting parsed JSON paln in plan_result of data
    parsed = plan_result["data"]
    plan = parsed.get("plan",[]) if isinstance(parsed,dict) else []
    explain = parsed.get("explain", "") if isinstance(parsed,dict) else []
 
    # If user requested a dry run, do NOT execute the plan — just return the plan for approval
    # dry_run is helpful when you want a human to confirm the plan before any actions execute
    if dry_run:
        # return the plan and explanation without executing any tools
        return {
            "ok": True,
            "mode": "dry_run",
            "plan": plan,
            "explain": explain,
            "trace": [],
            "answer": None,
        }
   
    try:
        trace = execute_plan(plan=plan)
 
    except Exception as e :
        logger.exception(f"Execution of plan failed : {str(e)}")
        return {
            "ok": False,
            "stage": "execution",
            "error": str(e),
            "plan": plan,
            "trace": None,
        }
 
    try:
        final_answer = synthesize_answer(user_query=user_query, trace=trace)
    except Exception as e:
        logger.exception("Syntesis step failed")
        return {
            "ok": False,
            "stage": "synthesis",
            "error": str(e),
            "plan": plan,
            "trace": trace,
            "answer": None,
        }
 
    return {
        "ok": trace,
        "stage" : "completed",
        "plan" : plan,
        "explain" : explain,
        "trace": trace,
        "answer" : final_answer
    }
 