import json
import os
import operator
from pathlib import Path
from typing import Annotated, List, Dict, TypedDict, Any
from langchain_ollama import OllamaLLM
from langgraph.graph import StateGraph, END, START

# --- Environment Setup ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "OPP-115"
CONFIG_PATH = BASE_DIR / "config" / "prompts.json"

# Initialize LLM with strict temperature for consistency
llm_engine = OllamaLLM(model="gpt-oss:120b-cloud", temperature=0.1)

class AnalysisState(TypedDict):
    """Schema for the graph state maintaining policy context and agent findings."""
    policy_id: int
    policy_text: str
    segments: List[str]
    config: Dict
    iteration: int
    brainstorm_notes: str
    raw_findings: Annotated[Dict[str, Any], operator.ior]
    # OPP-115 Taxonomy mapping
    first_party: list
    third_party: list
    user_choice: list
    user_access: list
    data_retention: list
    data_security: list
    policy_change: list
    do_not_track: list
    specific_audiences: list
    other: list
    compliance_score: int

def get_prompt_library():
    """Retrieves agent persona definitions from local configuration."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return {}

PROMPT_COLLECTION = get_prompt_library()

def load_policy_text(policy_id: int):
    """Resolves policy file path and extracts raw content."""
    source_dirs = [
        DATA_PATH / "sanitized_policies",
        DATA_PATH / "raw_policies",
        DATA_PATH
    ]
    
    matches = []
    for directory in source_dirs:
        if not directory.exists(): continue
        matches.extend(list(directory.glob(f"{policy_id}_*.html")))
        matches.extend(list(directory.glob(f"{policy_id}.html")))

    if not matches:
        raise FileNotFoundError(f"Policy ID {policy_id} could not be located in dataset directories.")
    
    return matches[0].read_text(encoding='utf-8')

# --- Graph Nodes ---

def segment_node(state: AnalysisState):
    """Splits policy text into processable chunks for LLM context windows."""
    content = state['policy_text']
    chunks = [s.strip() for s in content.split('|||') if s.strip()]
    return {"segments": chunks[:25], "raw_findings": {}, "iteration": 0}

def role_node(state: AnalysisState, role_name: str):
    """Generic node for expert agent execution (DPO, Subject, or Authority)."""
    version = state['config'].get('prompts', {}).get(role_name, "v2")
    system_prompt = PROMPT_COLLECTION.get(role_name, {}).get(version, "Analyze policy text.")
    
    text_context = "\n".join(state['segments'])
    feedback = f"\n\nIterative Feedback: {state['brainstorm_notes']}" if state.get("brainstorm_notes") else ""

    full_query = f"{system_prompt}{feedback}\n\nCONTENT:\n{text_context}\n\nOUTPUT: VALID JSON"
    
    try:
        raw_response = llm_engine.invoke(full_query)
        json_str = raw_response.split("```json")[-1].split("```")[0].strip() if "```" in raw_response else raw_response.strip()
        data = json.loads(json_str)
    except Exception as e:
        data = {"status": "error", "message": str(e)}
    
    return {"raw_findings": {role_name: data}}

def critic_node(state: AnalysisState):
    """Audits agent results and normalizes findings into the project taxonomy."""
    mode = state['config'].get('prompts', {}).get("critic", "strict")
    critic_prompt = PROMPT_COLLECTION.get("critic", {}).get(mode, "Review and map data.")
    
    aggregated_data = json.dumps(state['raw_findings'])
    query = f"{critic_prompt}\n\nINPUT DATA: {aggregated_data}\n\nOUTPUT: Mapped JSON"
    
    try:
        response = llm_engine.invoke(query)
        json_str = response.split("```json")[-1].split("```")[0].strip() if "```" in response else response.strip()
        normalized = json.loads(json_str)
        return {k: [{"findings": v}] if isinstance(v, list) else [] for k, v in normalized.items()}
    except:
        return {}

def brainstorm_node(state: AnalysisState):
    """Generates revision instructions for agents if data gaps are detected."""
    critical_categories = ['first_party', 'third_party', 'user_choice', 'user_access', 'data_security']
    missing = [c for c in critical_categories if not state.get(c)]
            
    notes = f"Incomplete analysis for: {', '.join(missing)}. Please re-evaluate segments for these specific attributes."
    return {"iteration": state['iteration'] + 1, "brainstorm_notes": notes}

def finalize_node(state: AnalysisState):
    """Aggregates final findings to calculate the document transparency index."""
    count = 0
    categories = ['first_party', 'third_party', 'user_choice', 'user_access', 
                  'data_retention', 'data_security', 'policy_change', 
                  'do_not_track', 'specific_audiences']
    
    for cat in categories:
        data = state.get(cat, [])
        if data and len(data[0].get('findings', [])) > 0:
            count += 1
    
    final_score = min(100, count * 11)
    return {"compliance_score": final_score}

# --- Router Logic ---

def should_brainstorm(state: AnalysisState):
    """Router determining if workflow should loop for higher confidence analysis."""
    is_iterative = state['config'].get("iterative_mode", False)
    min_threshold = state['config'].get("brainstorm_threshold", 65)
    current_val = state.get('compliance_score', 0)
    
    if is_iterative and state['iteration'] < 1:
        if current_val < min_threshold:
            return "brainstorm"
    return "finalize"

# --- Graph Assembly ---

def create_analyzer():
    """Compiles the agentic workflow using LangGraph."""
    graph = StateGraph(AnalysisState)
    
    graph.add_node("segment", segment_node)
    graph.add_node("dpo", lambda s: role_node(s, "dpo"))
    graph.add_node("subject", lambda s: role_node(s, "subject"))
    graph.add_node("authority", lambda s: role_node(s, "authority"))
    graph.add_node("critic", critic_node)
    graph.add_node("brainstorm", brainstorm_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("segment")
    
    # Layered expert distribution
    graph.add_edge("segment", "dpo")
    graph.add_edge("segment", "subject")
    graph.add_edge("segment", "authority")
    
    # Consensus collection
    graph.add_edge("dpo", "critic")
    graph.add_edge("subject", "critic")
    graph.add_edge("authority", "critic")

    # Evaluation and Routing
    graph.add_conditional_edges(
        "critic",
        should_brainstorm,
        {
            "brainstorm": "brainstorm",
            "finalize": "finalize"
        }
    )
    
    # Feedback loop to Experts
    graph.add_edge("brainstorm", "dpo")
    graph.add_edge("brainstorm", "subject")
    graph.add_edge("brainstorm", "authority")
    
    graph.add_edge("finalize", END)
    
    return graph.compile()

def analyze_policy(policy_id: int, config: Dict = None):
    """Main interface for processing policies via the agentic framework."""
    if config is None:
        config = {
            "iterative_mode": True,
            "prompts": {"dpo": "v2", "subject": "v2", "authority": "v1", "critic": "strict"}
        }
    
    policy_content = load_policy_text(policy_id)
    engine = create_analyzer()
    
    initial_context = {
        'policy_id': int(policy_id),
        'policy_text': policy_content,
        'config': config,
        'iteration': 0,
        'brainstorm_notes': "",
        'raw_findings': {},
        'segments': []
    }
    
    return engine.invoke(initial_context)

if __name__ == "__main__":
    results = analyze_policy(20)
    print(f"Workflow Terminated. Final Score: {results['compliance_score']}/100")