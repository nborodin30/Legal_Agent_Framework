import streamlit as st
import streamlit.components.v1 as components
import time
import pandas as pd
from src.analyzer import create_analyzer, analyze_policy, get_prompt_library
from src.metrics import OPP115Evaluator
prompts = get_prompt_library()
def render_mermaid(code):
    components.html(
        f"""
        <div class="mermaid" style="display: flex; justify-content: center;">
            {code}
        </div>
        <script type="module">
            import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
            mermaid.initialize({{ 
                startOnLoad: true, 
                theme: 'base',
                themeVariables: {{
                    'primaryColor': '#e8eaff',
                    'edgeLabelBackground':'#ffffff',
                    'tertiaryColor': '#f9f9f9'
                }}
            }});
        </script>
        """,
        height=600,
    )

st.set_page_config(page_title="Legal Framework", page_icon="⚖️", layout="wide")

# Persistent components
evaluator = OPP115Evaluator()
app_engine = create_analyzer()

# --- Sidebar ---
st.sidebar.title("Configuration")
analysis_mode = st.sidebar.radio("Analysis Mode", ["Linear (Standard)", "Iterative (Brainstorming)"])
bs_threshold = st.sidebar.slider("Brainstorming Threshold", 0, 100, 65)
target_policy = st.sidebar.text_input("Policy ID", value="20")

st.sidebar.divider()

run_analysis = st.sidebar.button("Run Analysis", width='stretch')
run_benchmark = st.sidebar.button("Run Golden Sample", width='stretch')

if run_benchmark:
    st.session_state.run_benchmark = True

# --- Main Interface ---
st.title("⚖️ Agentic Legal Framework")
is_iterative = "Iterative" in analysis_mode

tab_single, tab_bench, tab_prompts = st.tabs(["🔍 Single Analysis", "📊 Benchmarking", "📝 Agent Prompts"])

with tab_single:
    col_graph, col_output = st.columns([1, 1])
    
    with col_graph:
        st.markdown("#### System Architecture")
        workflow_diag = """
        graph TD
            Start((START)) --> Seg[Segment Node]
            
            subgraph Agents
                direction LR
                DPO[DPO Agent]
                SUB[Subject Agent]
                AUTH[Authority Agent]
            end

            Seg --> DPO
            Seg --> SUB
            Seg --> AUTH

            DPO --> Critic{Critic / Auditor}git
            SUB --> Critic
            AUTH --> Critic

            Critic -.->|Score < Threshold| BS[Brainstorming]
            Critic -.->|Score >= Threshold| Fin[Finalize]

            BS --> Agents
            Fin --> End((END))
            
            classDef expert fill:#e8eaff,stroke:#5c6bc0,stroke-width:2px;
            classDef logic fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
            class DPO,SUB,AUTH expert;
            class Critic logic;
        """
        render_mermaid(workflow_diag)

    with col_output:
        st.markdown("#### Execution Trace")
        
        status_box = None 

        if run_analysis:
            try:
                with st.status(f"Processing Policy #{target_policy}...", expanded=True) as status:
                    status_box = status
                    
                    params = {
                        "iterative_mode": is_iterative, 
                        "brainstorm_threshold": bs_threshold,
                        "prompts": {"dpo": "v2", "subject": "v2", "authority": "v1", "critic": "strict"}
                    }
                    
                    state = analyze_policy(target_policy, config=params)
                    
                    status.write("✅ Knowledge extraction complete")
                    status.update(label="Analysis Finished", state="complete")

                # Results Display
                metrics, err = evaluator.get_metrics(target_policy, state)
                
                if not err:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("F1-Score", f"{metrics['f1']:.2f}", help="Harmonic mean of Precision and Recall")
                    m2.metric("Precision", f"{metrics['precision']:.2f}", help="Accuracy of detected categories")
                    m3.metric("Recall", f"{metrics['recall']:.2f}", help="Completeness of discovery against Ground Truth")
                else:
                    st.warning(f"Metrics unavailable: {err}")

                st.divider()                
                st.metric("Compliance Score", f"{state.get('compliance_score', 0)}/100")

            except FileNotFoundError as e:
                if status_box: status_box.update(label="Error", state="error")
                st.error(f"Dataset Error: {str(e)}")
            except Exception as e:
                if status_box: status_box.update(label="System Error", state="error")
                st.error(f"Execution failed: {str(e)}")
        else:
            st.info("Select parameters and run analysis to view results.")

with tab_bench:
    st.subheader("Performance Benchmark")
    
    if st.session_state.get('run_benchmark'):
        sample_ids = ["20", "21", "26", "32", "33"]
        stats = []
        
        progress = st.progress(0)
        for idx, pid in enumerate(sample_ids):
            progress.progress((idx + 1) / len(sample_ids))
            
            p_config = {"iterative_mode": is_iterative, "brainstorm_threshold": bs_threshold}
            result = analyze_policy(pid, config=p_config)
            m, _ = evaluator.get_metrics(pid, result)
            
            if m:
                stats.append({
                    "Policy": pid,
                    "F1": round(m['f1'], 3),
                    "Recall": round(m['recall'], 3),
                    "Score": result['compliance_score']
                })

        df = pd.DataFrame(stats)
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        avg_f1 = df["F1"].mean()
        st.success(f"Benchmark finished. Mean F1: {avg_f1:.4f}")
    else:
        st.info("Click 'Run Golden Sample' to evaluate system stability.")
with tab_prompts:
    st.subheader("Agent Persona Definitions")
    st.markdown("""
        These instructions define the specialized roles of each agent. 
        The framework uses these personas to ensure multi-perspective legal analysis.
    """)

    # Displaying prompts in an organized way
    roles = {
        "dpo": "🛡️ Data Protection Officer (DPO)",
        "subject": "👤 Data Subject (User Perspective)",
        "authority": "🏛️ Regulatory Authority",
        "critic": "⚖️ Critic / Auditor"
    }

    for role_id, role_name in roles.items():
        with st.expander(role_name, expanded=False):
            # Show versions if available, otherwise show base prompt
            role_data = prompts.get(role_id, {})
            if isinstance(role_data, dict):
                for version, text in role_data.items():
                    st.caption(f"Version: {version}")
                    st.info(text)
            else:
                st.info(role_data if role_data else "No prompt defined for this agent.")

    st.divider()
    st.caption("Instructions are pulled dynamically from `config/prompts.json`.")