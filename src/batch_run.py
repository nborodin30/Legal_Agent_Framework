import sys
import os
import json
import time
from datetime import datetime
from pathlib import Path

# Fix ModuleNotFoundError
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analyzer import analyze_policy
from src.metrics import OPP115Evaluator

CONFIG = {
    "active_agents": ["dpo", "subject", "authority"],
    "use_critic": True,
    "prompts": {"dpo": "v2", "subject": "v2", "authority": "v1", "critic": "strict"}
}

def run():
    evaluator = OPP115Evaluator()
    policies_dir = Path("./OPP-115/sanitized_policies")
    all_ids = sorted(list(set([int(f.name.split('_')[0]) for f in policies_dir.glob("*.html")])))
    
    results = []
    print(f"🚀 Starting analysis for {len(all_ids)} policies...")

    for pid in all_ids:
        try:
            res = analyze_policy(pid, CONFIG)
            metrics, err = evaluator.get_metrics(pid, res)
            if not err:
                results.append({"policy_id": pid, "f1": metrics['f1'], "compliance": res['compliance_score']})
                print(f"✅ Policy #{pid} | F1: {metrics['f1']:.2f}")
        except Exception as e:
            print(f"❌ Error on #{pid}: {e}")

    with open("final_report.json", "w") as f:
        json.dump(results, f, indent=2)
    print("🏁 Done! Results saved to final_report.json")

if __name__ == "__main__":
    run()