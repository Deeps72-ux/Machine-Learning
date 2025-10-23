# streamlit_ml_report.py

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from matplotlib.backends.backend_pdf import PdfPages

# --- Helper Functions ---

class SimpleLinearRegression:
    def __init__(self, learning_rate=0.01):
        self.slope = 0.0
        self.intercept = 0.0
        self.learning_rate = learning_rate
        self.trace = []

    def predict(self, x):
        return self.slope * x + self.intercept

    def update(self, x, y_true, x_data, y_data):
        y_pred = self.predict(x)
        error = y_pred - y_true
        self.slope -= self.learning_rate * error * x
        self.intercept -= self.learning_rate * error
        loss = self.compute_loss(x_data, y_data)
        self.trace.append((self.slope, self.intercept, loss))

    def compute_loss(self, x, y):
        y_pred = self.predict(x)
        return np.mean((y_pred - y) ** 2) / 2

    def show_equation(self):
        return f"y = {self.slope:.4f} * x + {self.intercept:.4f}"

# --- Streamlit App ---
st.set_page_config(page_title="Simple Linear Regression Learner", layout="wide")
st.title("\U0001F4C8 Simple Linear Regression Trainer")

with st.sidebar:
    st.header("Configure Model")
    true_slope = st.number_input("True Slope (m)", value=3.0, step=0.1)
    true_intercept = st.number_input("True Intercept (c)", value=5.0, step=0.1)
    learning_rate = st.number_input("Learning Rate", value=0.0001, format="%.6f")
    n_train = st.number_input("Number of Training Points", value=1000, min_value=100)
    n_test = st.number_input("Number of Test Points", value=200, min_value=50)
    generate_pdf = st.checkbox("Generate PDF Report", value=True)

if st.button("Train Model"):
    st.success("Training Started!")

    # --- Training Phase ---
    x_data = np.random.uniform(-10, 10, int(n_train))
    y_data = true_slope * x_data + true_intercept

    model = SimpleLinearRegression(learning_rate=learning_rate)
    y_predicted = []

    progress_bar = st.progress(0)
    for idx, (x, y) in enumerate(zip(x_data, y_data)):
        y_predicted.append(model.predict(x))
        model.update(x, y, x_data, y_data)
        if idx % 100 == 0:
            progress_bar.progress(min(idx / len(x_data), 1.0))

    progress_bar.progress(1.0)

    learned_eq = model.show_equation()

    # --- Plots ---
    st.subheader("Training Results")
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    sorted_idx = np.argsort(x_data)
    ax1.plot(x_data[sorted_idx], y_data[sorted_idx], 'bo', label='True y')
    ax1.plot(x_data[sorted_idx], np.array(y_predicted)[sorted_idx], 'r--', label='Predicted y')
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend()
    ax1.grid()
    st.pyplot(fig1)

    m_trace = [m for m, _, _ in model.trace]
    c_trace = [c for _, c, _ in model.trace]
    l_trace = [l for _, _, l in model.trace]

    m_vals = np.linspace(min(m_trace + [0]) - 1, max(m_trace + [0]) + 1, 50)
    c_vals = np.linspace(min(c_trace + [0]) - 1, max(c_trace + [0]) + 1, 50)
    M, C = np.meshgrid(m_vals, c_vals)
    Z = np.array([[np.mean((m * x_data + c - y_data) ** 2) / 2 for m in m_vals] for c in c_vals])

    st.subheader("Loss Surface and Descent Path")
    fig2 = plt.figure(figsize=(10, 6))
    ax2 = fig2.add_subplot(111, projection='3d')
    ax2.plot_surface(M, C, Z, alpha=0.6, cmap='viridis')
    ax2.plot(m_trace, c_trace, l_trace, color='r', marker='o', markersize=2)
    ax2.scatter(0, 0, 0, color='blue', s=80, label='Origin (0,0,0)')
    ax2.scatter(m_trace[-1], c_trace[-1], l_trace[-1], color='lime', s=100, label='Final Params')
    ax2.set_xlabel('Slope (m)')
    ax2.set_ylabel('Intercept (c)')
    ax2.set_zlabel('Loss (L)')
    ax2.legend()
    st.pyplot(fig2)

    # --- Testing Phase ---
    st.subheader("Testing Results")
    x_test = np.random.uniform(10, 20, int(n_test))
    y_test_true = true_slope * x_test + true_intercept
    y_test_pred = np.array([model.predict(x) for x in x_test])

    mae = np.mean(np.abs(y_test_true - y_test_pred))
    mse = np.mean((y_test_true - y_test_pred) ** 2)
    rmse = np.sqrt(mse)

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    sorted_idx_test = np.argsort(x_test)
    ax3.plot(x_test[sorted_idx_test], y_test_true[sorted_idx_test], 'go', label='True y')
    ax3.plot(x_test[sorted_idx_test], y_test_pred[sorted_idx_test], 'm--', label='Predicted y')
    ax3.set_xlabel("x (Test Data)")
    ax3.set_ylabel("y")
    ax3.legend()
    ax3.grid()
    st.pyplot(fig3)

    st.metric("Mean Absolute Error (MAE)", f"{mae:.4f}")
    st.metric("Mean Squared Error (MSE)", f"{mse:.4f}")
    st.metric("Root Mean Squared Error (RMSE)", f"{rmse:.4f}")

    if generate_pdf:
        pdf_output = "ML_Report_Streamlit.pdf"
        with PdfPages(pdf_output) as pdf_pages:
            pdf_pages.savefig(fig1)
            pdf_pages.savefig(fig2)
            pdf_pages.savefig(fig3)

        with open(pdf_output, "rb") as file:
            st.download_button(
                label="\U0001F4BE Download Full PDF Report",
                data=file,
                file_name=pdf_output,
                mime='application/pdf'
            )