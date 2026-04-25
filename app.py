import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import os
from engine.orchestrator import PoisonDashEngine

# --- PAGE CONFIG ---
st.set_page_config(page_title="PoisonDash | ML Security Benchmarking", layout="wide")

# --- GPU CHECK ---
device_name = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"

# --- SIDEBAR: CONFIGURATION ---
st.sidebar.title("🧪 PoisonDash Config")
st.sidebar.markdown("---")
st.sidebar.info(f"**Device:** {device_name}\n\n**Model:** {cuda_name}")

uploaded_file = st.sidebar.file_uploader("Upload Image Dataset (ZIP)", type=["zip"])

st.sidebar.subheader("1. Backbone Model")
model_choice = st.sidebar.selectbox(
    "Select Model Architecture",
    ["ResNet18", "ResNet50", "VGG16", "MobileNetV2"]
)

st.sidebar.subheader("2. Attack Parameters")
attack_type = st.sidebar.selectbox("Attack Type", ["narcissus"])

attack_params = {}
if attack_type == "narcissus":
    attack_params['target_class'] = st.sidebar.number_input("Target Class ID", min_value=0, max_value=999, value=1)
    attack_params['epsilon'] = st.sidebar.slider("Epsilon (Stealthiness)", 0.01, 0.3, 0.03)

poison_ratio = st.sidebar.slider("Poisoning Ratio (Data %)", 0.0, 0.5, 0.1)

st.sidebar.subheader("3. Detection (PoisonSpot)")
suspect_ratio = st.sidebar.slider("Suspect Ratio (Inspection Budget)", 0.01, 1.0, 0.1)

run_button = st.sidebar.button("🚀 Run Experiment", use_container_width=True)

# --- MAIN PANEL ---
st.title("🛡️ PoisonDash")
st.caption("Lightweight Poisoning Detection & Benchmarking Framework")

if uploaded_file is None:
    st.info("Please upload a dataset ZIP in the sidebar to begin.")
    st.image("https://via.placeholder.com/800x400.png?text=Waiting+for+Dataset+Upload...", use_container_width=True)

elif run_button:
    try:
        with st.spinner(f"Running {attack_type} attack and PoisonSpot detection..."):
            # Pass the uploaded_file object directly to the engine
            engine = PoisonDashEngine(model_name=model_choice)
            
            results = engine.run_full_experiment(
                dataset_path=uploaded_file, # Now passing the object, not a string path
                attack_type=attack_type,
                poison_ratio=poison_ratio,
                suspect_ratio=suspect_ratio,
                attack_kwargs=attack_params
            )

            # --- METRICS ---
            st.subheader("📊 Detection Performance")
            m1, m2, m3 = st.columns(3)
            m1.metric("Precision", f"{results['metrics']['precision']:.2%}")
            m2.metric("Recall", f"{results['metrics']['recall']:.2%}")
            m3.metric("F1-Score", f"{results['metrics']['f1']:.2%}")

            st.markdown("---")

            # --- VISUALIZATIONS ---
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.subheader("📉 Confusion Matrix")
                fig_cm, ax_cm = plt.subplots()
                sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=ax_cm)
                plt.xlabel("Predicted (Suspect)")
                plt.ylabel("Actual (Poison)")
                st.pyplot(fig_cm)

            with col_right:
                st.subheader("🌌 Latent Space Visualization")
                st.caption("Points colored by 'Actual Poison' status. Symbols show 'Suspect' flags.")
                
                df_viz = pd.DataFrame({
                    'x': results['embeddings'][:, 0],
                    'y': results['embeddings'][:, 1],
                    'Is_Poison': ["Poisoned" if x else "Clean" for x in results['ground_truth']],
                    'Is_Suspect': ["Flagged" if x else "Not Flagged" for x in results['predictions']]
                })

                from sklearn.manifold import TSNE
                if results['embeddings'].shape[1] > 2:
                    with st.spinner("Reducing dimensions via t-SNE..."):
                        tsne = TSNE(n_components=2, random_state=42)
                        coords = tsne.fit_transform(results['embeddings'])
                        df_viz['x'] = coords[:, 0]
                        df_viz['y'] = coords[:, 1]

                fig_scatter = px.scatter(
                    df_viz, x='x', y='y', 
                    color='Is_Poison',
                    symbol='Is_Suspect',
                    color_discrete_map={"Poisoned": "#EF553B", "Clean": "#636EFA"},
                    opacity=0.7,
                    template="plotly_white"
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

            with st.expander("🔍 View Raw Prediction Data"):
                st.write(df_viz)

    except Exception as e:
        st.error(f"Error during execution: {e}")