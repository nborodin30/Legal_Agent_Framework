import csv
from pathlib import Path

class OPP115Evaluator:
    def __init__(self, opp115_path="./OPP-115"):
        self.annotations_dir = Path(opp115_path) / "annotations"

    def get_metrics(self, policy_id, model_results):
        matches = list(self.annotations_dir.glob(f"{policy_id}_*.csv"))
        if not matches: return None, "No ground truth"
        
        gt_cats = set()
        with open(matches[0], mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 6: gt_cats.add(row[5])

        mapping = {
            "first_party": "First Party Collection/Use",
            "third_party": "Third Party Sharing/Collection",
            "user_choice": "User Choice/Control",
            "user_access": "User Access, Edit and Deletion",
            "data_retention": "Data Retention",
            "data_security": "Data Security",
            "policy_change": "Policy Change",
            "do_not_track": "Do Not Track",
            "specific_audiences": "International and Specific Audiences"
        }
        
        pred_cats = set()
        for key, opp_name in mapping.items():
            data = model_results.get(key, [])
            if data and len(data[0].get('findings', [])) > 0:
                pred_cats.add(opp_name)

        tp = len(pred_cats & gt_cats)
        fp = len(pred_cats - gt_cats)
        fn = len(gt_cats - pred_cats)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {'f1': f1, 'precision': precision, 'recall': recall}, None