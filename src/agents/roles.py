import json
import operator
from typing import Annotated, Dict, Any, TypedDict, List
from langchain_community.llms import Ollama

# Initialize the 120B model
llm = Ollama(model="gpt-oss:120b-cloud")

class AnalysisState(TypedDict):
    policy_id: int
    policy_text: str
    config: Dict
    prompt_library: Dict
    # Reducer allows parallel updates to this dictionary
    raw_findings: Annotated[Dict[str, Any], operator.ior] 
    # Final categorized findings
    first_party: List[Dict]; third_party: List[Dict]; user_choice: List[Dict]
    user_access: List[Dict]; data_retention: List[Dict]; data_security: List[Dict]
    policy_change: List[Dict]; do_not_track: List[Dict]; specific_audiences: List[Dict]

def role_node(state: AnalysisState, role_name: str):
    """Execution node for DPO, Subject, and Authority agents."""
    ver = state['config']['prompts'].get(role_name, "v2")
    base_prompt = state['prompt_library'].get(role_name, {}).get(ver, "")
    
    full_prompt = f"{base_prompt}\n\nPOLICY TEXT:\n{state['policy_text']}\n\nRETURN ONLY VALID JSON."
    
    try:
        response = llm.invoke(full_prompt)
        clean_json = response.split("```json")[-1].split("```")[0].strip() if "```" in response else response.strip()
        findings = json.loads(clean_json)
    except Exception:
        findings = {}
    
    return {"raw_findings": {role_name: findings}}

def critic_node(state: AnalysisState):
    """The auditor node that synthesizes parallel findings into the final state."""
    ver = state['config']['prompts'].get('critic', 'strict')
    base_prompt = state['prompt_library'].get('critic', {}).get(ver, "")
    
    # Pass combined raw_findings from all agents to the Critic
    full_prompt = f"{base_prompt}\n\nAGENT FINDINGS:\n{json.dumps(state['raw_findings'])}\n\nRETURN ONLY VALID JSON."
    
    try:
        response = llm.invoke(full_prompt)
        clean_json = response.split("```json")[-1].split("```")[0].strip() if "```" in response else response.strip()
        final_findings = json.loads(clean_json)
        
        # Ensure findings are wrapped in the format expected by the Evaluator
        for key in final_findings:
            if isinstance(final_findings[key], list):
                final_findings[key] = [{"findings": final_findings[key]}]
    except Exception:
        final_findings = {}

    return final_findings