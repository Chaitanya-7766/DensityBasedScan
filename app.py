import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="DBSCAN Clustering",
    page_icon="🔍",
    layout="wide"
)

# =====================================
# TITLE
# =====================================

st.title("🔍 DBSCAN Clustering")

st.markdown("""
Density-Based Spatial Clustering of Applications with Noise (DBSCAN)
""")

st.markdown("---")

# =====================================
# FILE UPLOADER
# =====================================

uploaded_file = st.file_uploader(
    "Upload Mall_Customers.csv",
    type=["csv"]
)

if uploaded_file is not None:

    # =====================================
    # LOAD DATA
    # =====================================

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # =====================================
    # FEATURE SELECTION
    # =====================================

    X = df.iloc[:, [3, 4]].values

    # =====================================
    # FEATURE SCALING
    # =====================================

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # =====================================
    # PARAMETERS
    # =====================================

    st.markdown("---")

    st.subheader("DBSCAN Parameters")

    col1, col2 = st.columns(2)

    with col1:

        eps = st.slider(
            "eps",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1
        )

    with col2:

        min_samples = st.slider(
            "min_samples",
            min_value=2,
            max_value=20,
            value=5
        )

    # =====================================
    # RUN DBSCAN
    # =====================================

    if st.button(
        "Run DBSCAN",
        use_container_width=True
    ):

        dbscan = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        clusters = dbscan.fit_predict(
            X_scaled
        )

        df["Cluster"] = clusters

        # =====================================
        # CLUSTER INFO
        # =====================================

        n_clusters = len(
            set(clusters)
        ) - (1 if -1 in clusters else 0)

        noise_points = list(
            clusters
        ).count(-1)

        st.success(
            f"Clusters Found: {n_clusters}"
        )

        st.warning(
            f"Noise Points: {noise_points}"
        )

        # =====================================
        # CLUSTER VISUALIZATION
        # =====================================

        st.markdown("---")

        st.subheader(
            "Cluster Visualization"
        )

        fig1, ax1 = plt.subplots(
            figsize=(10,6)
        )

        sns.scatterplot(

            x=X_scaled[:,0],

            y=X_scaled[:,1],

            hue=clusters,

            palette="Set1",

            s=100,

            ax=ax1
        )

        ax1.set_title(
            "DBSCAN Clustering"
        )

        ax1.set_xlabel(
            "Annual Income (Scaled)"
        )

        ax1.set_ylabel(
            "Spending Score (Scaled)"
        )

        st.pyplot(fig1)

        # =====================================
        # NOISE VISUALIZATION
        # =====================================

        st.markdown("---")

        st.subheader(
            "Noise Point Detection"
        )

        fig2, ax2 = plt.subplots(
            figsize=(10,6)
        )

        ax2.scatter(

            X_scaled[:,0],

            X_scaled[:,1],

            c=clusters,

            cmap="rainbow",

            s=80
        )

        if noise_points > 0:

            ax2.scatter(

                X_scaled[clusters==-1,0],

                X_scaled[clusters==-1,1],

                color="black",

                s=150,

                label="Noise"
            )

            ax2.legend()

        ax2.set_title(
            "DBSCAN Noise Detection"
        )

        st.pyplot(fig2)

        # =====================================
        # CLUSTER COUNTS
        # =====================================

        st.markdown("---")

        st.subheader(
            "Customers per Cluster"
        )

        cluster_counts = df[
            "Cluster"
        ].value_counts()

        st.dataframe(
            cluster_counts
        )

        st.bar_chart(
            cluster_counts
        )

        # =====================================
        # CLUSTER STATISTICS
        # =====================================

        st.markdown("---")

        st.subheader(
            "Cluster Statistics"
        )

        cluster_stats = df.groupby(
            "Cluster"
        ).mean(
            numeric_only=True
        )

        st.dataframe(
            cluster_stats
        )

        # =====================================
        # OUTPUT DATA
        # =====================================

        st.markdown("---")

        st.subheader(
            "Clustered Dataset"
        )

        st.dataframe(
            df.head(20)
        )

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.info(
    """
    DBSCAN Clustering

    Parameters:
    • eps → Neighborhood Radius
    • min_samples → Minimum Points

    Special Feature:
    • Automatically Detects Outliers
    • No Need To Specify Number of Clusters

    Noise Points:
    • Label = -1
    """
)