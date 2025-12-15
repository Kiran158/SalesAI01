from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List,Dict,Any
 
import time
import json
import os
 
from app.services.agent_service import agent_run, plan_with_LLM, execute_plan
from app.services.agent_service import logger as app_logger
from app.models.schemas import (AgentRequest, AgentResponse,PlanOnlyRequest)
 
router = APIRouter(
    prefix="/agent",
    tags=["Agentic AI"]
    )
 
 
 
# 1. agent request schema -> schema.py -> query :str, dry_run  :optional(bool), persist_trace :optional(bool)
# 2. plan_only request schema -> query :str
# 3. agent response -> ok(bool), stage(optional:str), plan : optional(Dict[str, ANy])
# Explaing optional of string, trace : optiona[List[Dict[str, ANy]]] , answer : optinal(str), Error : Optional(str)
# assign default value as none for all except ok
 
# Helper function
 
TRACES_DIR = "logs"
TRACES_FILE = os.path.join(TRACES_DIR,"agent_traces.jsonl")
 
os.makedirs(TRACES_DIR, exist_ok=True)
 
def persists_trace_to_file(obj:Dict[str,Any])-> None:
    # Append a json line with timestamp to logs/agent_traces.jsonl
 
    try:
        with open(TRACES_FILE,mode="a",encoding="utf-8") as fh:
            fh.write(json.dumps(obj, default=str, ensure_ascii=False) + "\n")
 
    except Exception as e:
        # do not break the agent flow for the trace persistant failure logs and continue
 
        app_logger.exception("Failed to persis agent trace %s", e)
 
   
@router.post("/run",response_model= AgentResponse)
def run_agent(req: AgentRequest):
    # Run the full agent : plan -> execute -> syntesise
    # Use dry_run = true to only return the plan for approval
 
    start_ts = time.time()
 
    # STEP 1
 
    # ask the planner for the plan + explanation
    plan_res= plan_with_LLM(req.query)
    print("plan_res : ", plan_res)
    if not plan_res.get("ok"):
        raise HTTPException(status_code=500, detail=f"Planner Failed : {plan_res.get("error")}")
   
    parsed = plan_res["data"]
    plan = parsed.get("plan",[]) if isinstance(parsed,dict) else []
    explain = parsed.get("explain","")
 
   
    # STEP 2
    # if dry run gets executed return with plan without execution
 
    if req.dry_run:
        return {
            "ok": True,
            "stage" : "dry_run",
             "plan" : plan,
             "explain" : explain,
             "trace" : [],
             "answer" : None
        }
   
 
    # STEP 3 : Execute plan
 
    try:
        trace = execute_plan(plan=plan)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Execution failed : {e}")
   
 
    # Step 4 : optinally persist trace for audit
 
    if req.persist_trace:
        record = {
            "ts" : time.time(),
            "query" : req.query,
            "plan" : plan,
            "explain" : explain,
            "trace" : trace
        }
   
    persists_trace_to_file(record)
 
 
    # STEP 5
    # compose final response using agent_run ,syntesize or resue existing syntesis
    # we call the agent_run to keep the behaviour consistant [ agent runs -> plan -> execute -> synthasis]
    # beacuse we already did plan + execute call to aegnt_run , for synthasis it will duplicate
    # so we will construct final response here using syntesis fucntion which is directly available to us
 
    from app.services.agent_service import synthesize_answer
    answer = synthesize_answer(user_query=req.query, trace=trace)
 
    ellapsed = time.time() - start_ts
    return {
        "ok": True,
        "stage" : "completed",
        "plan" : plan,
        "explain" : explain,
        "trace" : trace,
        "answer" : answer,
        "ellapsed" : ellapsed
    }
 
@router.post("/planonly", response_model=AgentResponse)
def plan_only(req:PlanOnlyRequest):
    # return only the plan using the planner LLM [ we will use it for approval and debugging]
   
    plan_res = plan_with_LLM(user_query= req.query)
    if not plan_res.get("ok"):
        raise HTTPException(status_code=500, detail=f"Planner failed : {plan_res.get("error")}")
   
    parsed = plan_res["data"]
    plan= parsed.get("plan",[]) if isinstance(parsed, dict) else[]
    explain = parsed.get("explain","")
 
    return {
        "ok": True,
        "stage": "completed",
        "plan" : plan,
        "explain": explain
    }
 
 
@router.post("/debug", response_model= AgentResponse)
def debug_agent(req:AgentRequest):
    # debug endpoint returns planner raw response and an executed trace without synthesis answer usefull for diagonising parsing differences in LLM sdk versions
 
    plan_res = plan_with_LLM(user_query=req.query)
    if not plan_res.get("ok"):
        raise HTTPException(status_code=500, detail=f"Planner failed : {plan_res.get("error")}")
   
    parsed = plan_res["data"]
    plan= parsed.get("plan",[]) if isinstance(parsed, dict) else[]
    explain = parsed.get("explain","")
 
    try:
        trace = execute_plan(plan=plan)
    except Exception as e:
         return {"ok": False, "stage": "execution", "error": str(e), "plan": plan}
   
    # return raw planner output for inspection as well
    return {"ok": True, "stage": "debug", "plan": plan, "explain": explain, "trace": trace, "answer": None}