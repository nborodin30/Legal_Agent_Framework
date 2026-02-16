import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def generate_visual_report(report_path="results/final_report.json"):
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'r') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data['detailed_results'])
    
    # Statistics calculation
    avg_f1 = df['f1_score'].mean()
    
    # Plot 1: F1 Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['f1_score'], bins=15, kde=True, color='royalblue')
    plt.axvline(avg_f1, color='red', linestyle='--', label=f'Mean F1: {avg_f1:.4f}')
    plt.title('Framework Performance Distribution (OPP-115)')
    plt.legend()
    plt.savefig("results/figures/f1_distribution.png")
    
    # Plot 2: Precision vs Recall Scatter
    plt.figure(figsize=(8, 8))
    sns.scatterplot(data=df, x='recall', y='precision', hue='f1_score', palette='viridis')
    plt.title('Precision vs Recall (115 Policy Batch)')
    plt.savefig("results/figures/pr_scatter.png")
    
    print(f"✅ Graphics generated in results/figures/")

if __name__ == "__main__":
    generate_visual_report()