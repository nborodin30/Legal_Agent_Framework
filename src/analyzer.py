import json
import os
import operator
from pathlib import Path
from typing import Annotated, List, Dict, TypedDict, Any
from html.parser import HTMLParser
from langchain_ollama import OllamaLLM
from langgraph.graph import StateGraph, END, START

# Paths relative to the project root
ROOT_DIR = Path(__file__).parent.parent
OPP115_PATH = ROOT_DIR / "OPP-115"
PROMPTS_PATH = ROOT_DIR / "config" / "prompts.json"

llm = OllamaLLM(model="gpt-oss:120b-cloud", temperature=0.1)

class AnalysisState(TypedDict):
    policy_id: int
    policy_text: str
    segments: List[str]
    config: Dict
    raw_findings: Annotated[Dict[str, Any], operator.ior]
    first_party: list; third_party: list; user_choice: list; user_access: list
    data_retention: list; data_security: list; policy_change: list
    do_not_track: list; specific_audiences: list; other: list
    compliance_score: int

def load_prompts():
    if PROMPTS_PATH.exists():
        with open(PROMPTS_PATH, "r") as f:
            return json.load(f)
    return {}

PROMPT_LIB = load_prompts()

# --- Nodes ---
def load_policy_text(policy_id: int):
    policies_dir = OPP115_PATH / "sanitized_policies"
    html_matches = list(policies_dir.glob(f"{policy_id}_*.html"))
    if not html_matches: raise FileNotFoundError(f"Policy {policy_id} not found")
    with open(html_matches[0], 'r', encoding='utf-8') as f:
        return f.read()

def segment_node(state):
    text = state['policy_text']
    segments = [s.strip() for s in text.split('|||') if s.strip()]
    return {"segments": segments[:25], "raw_findings": {}}

def role_node(state, role_name):
    ver = state['config']['prompts'].get(role_name, "v2")
    base_prompt = PROMPT_LIB.get(role_name, {}).get(ver, "Analyze.")
    context = "\n".join(state['segments'])
    prompt = f"{base_prompt}\n\nTEXT:\n{context}\n\nRETURN JSON ONLY."
    try:
        response = llm.invoke(prompt)
        clean = response.split("```json")[-1].split("```")[0].strip() if "```" in response else response.strip()
        findings = json.loads(clean)
    except:
        findings = {}
    return {"raw_findings": {role_name: findings}}

def critic_node(state):
    ver = state['config']['prompts'].get("critic", "strict")
    critic_prompt = PROMPT_LIB.get("critic", {}).get(ver, "Review.")
    raw_json = json.dumps(state['raw_findings'])
    prompt = f"{critic_prompt}\n\nDATA: {raw_json}\n\nMap to keys: first_party, third_party, etc. JSON ONLY."
    try:
        res = llm.invoke(prompt)
        clean = res.split("```json")[-1].split("```")[0].strip() if "```" in res else res.strip()
        data = json.loads(clean)
        return {k: [{"findings": v}] if isinstance(v, list) else [] for k, v in data.items()}
    except: return {}

def finalize_node(state):
    score = 0
    categories = ['first_party', 'third_party', 'user_choice', 'user_access', 'data_retention', 'data_security', 'policy_change', 'do_not_track', 'specific_audiences']
    for k in categories:
        cat_data = state.get(k, [])
        if cat_data and len(cat_data[0].get('findings', [])) > 0: score += 11
    return {"compliance_score": min(100, score)}

def analyze_policy(policy_id, config):
    text = load_policy_text(policy_id)
    workflow = StateGraph(AnalysisState)
    workflow.add_node("segment", segment_node)
    workflow.add_node("dpo", lambda s: role_node(s, "dpo"))
    workflow.add_node("subject", lambda s: role_node(s, "subject"))
    workflow.add_node("authority", lambda s: role_node(s, "authority"))
    workflow.add_node("critic", critic_node)
    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("segment")
    workflow.add_edge("segment", "dpo"); workflow.add_edge("segment", "subject"); workflow.add_edge("segment", "authority")
    workflow.add_edge("dpo", "critic"); workflow.add_edge("subject", "critic"); workflow.add_edge("authority", "critic")
    workflow.add_edge("critic", "finalize"); workflow.add_edge("finalize", END)
    
    app = workflow.compile()
    return app.invoke({'policy_id': policy_id, 'policy_text': text, 'config': config, 'raw_findings': {}})