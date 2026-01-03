import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from database import get_connection, create_tables

scaler = pickle.load(open("scaler.pkl", "rb"))
kmeans = pickle.load(open("kmeans.pkl", "rb"))

# Label: Low Income, Low Spending → “Budget”
# Label: High Income, High Spending → “High Spender”
# Label: Low Income, High Spending → “Young Spender”
# Label: High Income, Low Spending → “Low Spender”

create_tables()

if "manual_initialized" not in st.session_state:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("DELETE FROM customers")
    cur.execute("DELETE FROM segmentation_results")
    cur.execute("DELETE FROM manual_entries")

    conn.commit()
    conn.close()

    st.session_state["manual_initialized"] = True

def label_cluster(c):
    if c == 0:
        return "Budget"
    elif c == 1:
        return "High Spender"
    elif c == 2:
        return "Young Spender"
    elif c == 3:
        return "Low Spender"
    else:
        return "Unknown"



st.title("Customer Segmentation System")

st.subheader("Upload CSV → Save to DB → Assign Clusters")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.replace(" ", "_")

    rename_map = {}

    for col in df.columns:
        if "customer" in col.lower() and "id" in col.lower():
            rename_map[col] = "customer_id"
        if "gender" in col.lower():
            rename_map[col] = "gender"
        if "age" in col.lower():
            rename_map[col] = "age"
        if "income" in col.lower():
            rename_map[col] = "income"
        if "spending" in col.lower():
            rename_map[col] = "spending_score"

    df = df.rename(columns=rename_map)

    df["name"] = "Customer_" + df["customer_id"].astype(str)

    st.write("Cleaned Data:")
    st.dataframe(df)
    fig, ax = plt.subplots()
    scatter = ax.scatter(df['income'], df['spending_score'])
    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Spending Score")
    st.pyplot(fig)


    if st.button("Save to Database + Assign Clusters"):
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM customers")
        cur.execute("DELETE FROM segmentation_results")
        conn.commit()
        for _, row in df.iterrows():
            cur.execute("""
                INSERT INTO customers (name, age, income, spending_score, gender)
                VALUES (?, ?, ?, ?, ?)
            """, (row["name"], row["age"], row["income"], row["spending_score"], row["gender"]))
            conn.commit()

            customer_id = cur.lastrowid

            new_data = np.array([[ row["income"], row["spending_score"]]])
            scaled = scaler.transform(new_data)
            cluster = int(kmeans.predict(scaled)[0])

            cur.execute("""
                INSERT INTO segmentation_results (customer_id, cluster_label)
                VALUES (?, ?)
            """, (customer_id, cluster))
            conn.commit()

        conn.close()
        st.success("CSV Data Saved + Clusters Assigned!")


st.subheader("Enter Customer Data Manually")

with st.form("manual_form"):
    name = st.text_input("Name")
    age = st.number_input("Age", 1, 100)
    income = st.number_input("Annual Income", 0)
    spending = st.number_input("Spending Score (0-100)", 0, 100)
    gender = st.selectbox("Gender", ["Male", "Female"])
    submitted = st.form_submit_button("Predict Cluster")

if submitted:
    data = np.array([[income, spending]])
    scaled = scaler.transform(data)
    scaled_income = scaled[0][0]
    scaled_spending = scaled[0][1]
    cluster = int(kmeans.predict(scaled)[0])
    cluster_name = label_cluster(cluster)

    st.success(f"Predicted Cluster: {cluster} → {cluster_name}")
    st.info(f"Scaled Income: {scaled_income:.4f}")
    st.info(f"Scaled Spending Score: {scaled_spending:.4f}")

    conn = get_connection()
    cur = conn.cursor()

    conn.commit()
    cur.execute("""
        INSERT INTO manual_entries (name, age, income, spending_score, gender, cluster_label)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (name, age, income, spending, gender, cluster))

    conn.commit()
    conn.close()

    st.info("Manual data saved to manual_entries table!")


st.subheader("View CSV-Based Customer Data")

if st.checkbox("Show Customer Database Table"):
    conn = get_connection()
    df_out = pd.read_sql_query("""
        SELECT c.customer_id, c.name, c.age, c.income, c.spending_score, c.gender,
               s.cluster_label
        FROM customers c
        LEFT JOIN segmentation_results s
        ON c.customer_id = s.customer_id
    """, conn)
    conn.close()

    df_out["cluster_name"] = df_out["cluster_label"].apply(label_cluster)

    st.dataframe(df_out)


st.subheader("View Manual Entry Predictions")

if st.checkbox("Show Manual Entry Table"):
    conn = get_connection()
    df_manual = pd.read_sql_query("SELECT * FROM manual_entries", conn)
    conn.close()

    df_manual["cluster_name"] = df_manual["cluster_label"].apply(label_cluster)

    st.dataframe(df_manual)

st.subheader("Visualize Customer Distributions")

if uploaded_file is not None:
    if st.checkbox("Age vs Spending Pie Chart", key="pie_age_spending"):
        age_bins = [0, 20, 30, 40, 50, 60, 100]
        df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=["0-20","21-30","31-40","41-50","51-60","60+"])
        spending_per_age_group = df.groupby('age_group')['spending_score'].sum()
        fig1, ax1 = plt.subplots()
        ax1.pie(spending_per_age_group, labels=spending_per_age_group.index, autopct='%1.1f%%', startangle=90)
        ax1.set_title("Spending Score Distribution Across Age Groups")
        st.pyplot(fig1)

    if st.checkbox("Histogram of Spending Score", key="hist_spending"):
        fig2, ax2 = plt.subplots()
        ax2.hist(df['spending_score'], bins=10, color='skyblue', edgecolor='black')
        ax2.set_xlabel("Spending Score")
        ax2.set_ylabel("Number of Customers")
        ax2.set_title("Spending Score Distribution")
        st.pyplot(fig2)

    if st.checkbox("Histogram of Annual Income", key="hist_income"):
        fig3, ax3 = plt.subplots()
        ax3.hist(df['income'], bins=10, color='salmon', edgecolor='black')
        ax3.set_xlabel("Annual Income")
        ax3.set_ylabel("Number of Customers")
        ax3.set_title("Income Distribution")
        st.pyplot(fig3)


st.subheader("Visualize Customer Clusters")

if st.checkbox("Differnt Group",key="show_cluster_vis"):
    conn = get_connection()
    df_plot = pd.read_sql_query("""
        SELECT income, spending_score, cluster_label
        FROM customers c
        JOIN segmentation_results s
        ON c.customer_id = s.customer_id
    """, conn)
    conn.close()

    fig, ax = plt.subplots()

    scatter = ax.scatter(
        df_plot["income"],
        df_plot["spending_score"],
        c=df_plot["cluster_label"],
        s=80
    )

    # Add legend mapping
    handles = []
    labels = ["Budget", "High Spender", "Young Spender", "Low Spender"]

    for i, label in enumerate(labels):
        handles.append(plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=scatter.cmap(scatter.norm(i)), markersize=10))
    
    ax.legend(handles, labels, title="Cluster Types")

    ax.set_xlabel("Income")
    ax.set_ylabel("Spending Score")
    st.pyplot(fig)

