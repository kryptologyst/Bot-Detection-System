"""Streamlit demo for bot detection system."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from bot_detection import (
    BotDetector, FeatureExtractor, DataLoader, SessionDataGenerator,
    Evaluator, setup_logging, set_deterministic_seed
)


def load_model(model_path: str):
    """Load trained model."""
    try:
        model = BotDetector()
        model.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def generate_sample_data():
    """Generate sample data for demo."""
    generator = SessionDataGenerator()
    df = generator.generate_dataset(n_sessions=100, bot_ratio=0.3)
    return df


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Bot Detection System",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Bot Detection System")
    st.markdown("**Advanced behavioral analysis for bot identification**")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Model selection
    model_path = st.sidebar.text_input(
        "Model Path",
        value="assets/models/bot_detector.joblib",
        help="Path to trained model file"
    )
    
    # Load model
    model = None
    if st.sidebar.button("Load Model"):
        with st.spinner("Loading model..."):
            model = load_model(model_path)
            if model:
                st.sidebar.success("Model loaded successfully!")
            else:
                st.sidebar.error("Failed to load model")
    
    # Demo mode
    demo_mode = st.sidebar.checkbox("Demo Mode", value=True)
    
    if demo_mode:
        st.sidebar.info("Demo mode: Using synthetic data")
    else:
        st.sidebar.info("Real mode: Upload your own data")
    
    # Main content
    if model is None:
        st.warning("Please load a model first using the sidebar.")
        st.info("You can train a model using: `python scripts/train.py`")
        return
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Live Detection", "📊 Analysis", "📈 Evaluation", "ℹ️ About"])
    
    with tab1:
        st.header("Live Bot Detection")
        
        # Generate or upload data
        if demo_mode:
            if st.button("Generate Sample Data"):
                with st.spinner("Generating sample data..."):
                    df = generate_sample_data()
                    st.session_state.demo_data = df
                    st.success(f"Generated {len(df)} sample sessions")
        
        if "demo_data" in st.session_state:
            df = st.session_state.demo_data
            
            # Feature extraction
            feature_extractor = FeatureExtractor()
            X = feature_extractor.extract_features(df)
            
            # Make predictions
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)
            
            # Create results DataFrame
            results_df = pd.DataFrame({
                "Session ID": df["session_id"],
                "Duration": df["duration"],
                "Clicks/sec": df["clicks_per_second"],
                "Mouse Movements": df["mouse_movements"],
                "Bot Probability": probabilities[:, 1],
                "Prediction": ["Bot" if p == 1 else "Human" for p in predictions],
                "True Label": ["Bot" if l == 1 else "Human" for l in df["is_bot"]]
            })
            
            # Display results
            st.subheader("Detection Results")
            
            # Filters
            col1, col2, col3 = st.columns(3)
            with col1:
                min_prob = st.slider("Minimum Bot Probability", 0.0, 1.0, 0.0, 0.1)
            with col2:
                prediction_filter = st.selectbox("Filter by Prediction", ["All", "Bot", "Human"])
            with col3:
                show_correct = st.checkbox("Show Only Correct Predictions", value=False)
            
            # Apply filters
            filtered_df = results_df[results_df["Bot Probability"] >= min_prob]
            
            if prediction_filter != "All":
                filtered_df = filtered_df[filtered_df["Prediction"] == prediction_filter]
            
            if show_correct:
                filtered_df = filtered_df[filtered_df["Prediction"] == filtered_df["True Label"]]
            
            # Display table
            st.dataframe(
                filtered_df,
                use_container_width=True,
                height=400
            )
            
            # Summary statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Sessions", len(results_df))
            with col2:
                st.metric("Bots Detected", (predictions == 1).sum())
            with col3:
                st.metric("Detection Rate", f"{(predictions == 1).mean():.1%}")
            with col4:
                accuracy = (predictions == df["is_bot"]).mean()
                st.metric("Accuracy", f"{accuracy:.1%}")
    
    with tab2:
        st.header("Behavioral Analysis")
        
        if "demo_data" in st.session_state:
            df = st.session_state.demo_data
            
            # Feature extraction
            feature_extractor = FeatureExtractor()
            X = feature_extractor.extract_features(df)
            
            # Make predictions
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)
            
            # Create analysis DataFrame
            analysis_df = pd.DataFrame({
                "Session ID": df["session_id"],
                "Duration": df["duration"],
                "Clicks/sec": df["clicks_per_second"],
                "Mouse Movements": df["mouse_movements"],
                "Scroll Events": df["scroll_events"],
                "Typing Speed": df["typing_speed"],
                "Navigation Depth": df["navigation_depth"],
                "Bot Probability": probabilities[:, 1],
                "Prediction": predictions,
                "True Label": df["is_bot"]
            })
            
            # Behavioral patterns
            st.subheader("Behavioral Patterns")
            
            # Scatter plot
            fig = px.scatter(
                analysis_df,
                x="Clicks/sec",
                y="Duration",
                color="Prediction",
                size="Bot Probability",
                hover_data=["Session ID", "Mouse Movements", "Navigation Depth"],
                title="Click Rate vs Session Duration"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature distributions
            st.subheader("Feature Distributions")
            
            # Select features to plot
            feature_cols = ["Duration", "Clicks/sec", "Mouse Movements", "Scroll Events", "Typing Speed"]
            selected_features = st.multiselect(
                "Select Features to Plot",
                feature_cols,
                default=feature_cols[:3]
            )
            
            if selected_features:
                # Create subplots
                fig = make_subplots(
                    rows=len(selected_features),
                    cols=1,
                    subplot_titles=selected_features
                )
                
                for i, feature in enumerate(selected_features):
                    fig.add_trace(
                        go.Histogram(
                            x=analysis_df[feature],
                            name=feature,
                            showlegend=False
                        ),
                        row=i+1, col=1
                    )
                
                fig.update_layout(height=200*len(selected_features))
                st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance
            st.subheader("Feature Importance")
            
            feature_importance = model.get_feature_importance()
            if feature_importance:
                importance_df = pd.DataFrame(
                    list(feature_importance.items()),
                    columns=["Feature", "Importance"]
                ).head(15)
                
                fig = px.bar(
                    importance_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top 15 Most Important Features"
                )
                fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("Model Evaluation")
        
        if "demo_data" in st.session_state:
            df = st.session_state.demo_data
            
            # Feature extraction
            feature_extractor = FeatureExtractor()
            X = feature_extractor.extract_features(df)
            y = df["is_bot"]
            
            # Make predictions
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)
            
            # Calculate metrics
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score, f1_score,
                roc_auc_score, average_precision_score, confusion_matrix
            )
            
            accuracy = accuracy_score(y, predictions)
            precision = precision_score(y, predictions, zero_division=0)
            recall = recall_score(y, predictions, zero_division=0)
            f1 = f1_score(y, predictions, zero_division=0)
            roc_auc = roc_auc_score(y, probabilities[:, 1])
            avg_precision = average_precision_score(y, probabilities[:, 1])
            
            # Display metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", f"{accuracy:.3f}")
                st.metric("Precision", f"{precision:.3f}")
            with col2:
                st.metric("Recall", f"{recall:.3f}")
                st.metric("F1 Score", f"{f1:.3f}")
            with col3:
                st.metric("ROC AUC", f"{roc_auc:.3f}")
                st.metric("Avg Precision", f"{avg_precision:.3f}")
            
            # Confusion matrix
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y, predictions)
            
            fig = px.imshow(
                cm,
                text_auto=True,
                aspect="auto",
                title="Confusion Matrix",
                labels=dict(x="Predicted", y="Actual"),
                x=["Human", "Bot"],
                y=["Human", "Bot"]
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # ROC Curve
            st.subheader("ROC Curve")
            from sklearn.metrics import roc_curve
            
            fpr, tpr, _ = roc_curve(y, probabilities[:, 1])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC Curve'))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(dash='dash')))
            fig.update_layout(
                title="ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Precision-Recall Curve
            st.subheader("Precision-Recall Curve")
            from sklearn.metrics import precision_recall_curve
            
            precision_curve, recall_curve, _ = precision_recall_curve(y, probabilities[:, 1])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=recall_curve, y=precision_curve, mode='lines', name='PR Curve'))
            fig.update_layout(
                title="Precision-Recall Curve",
                xaxis_title="Recall",
                yaxis_title="Precision"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.header("About Bot Detection System")
        
        st.markdown("""
        ## Overview
        
        This bot detection system uses advanced behavioral analysis and machine learning
        to identify automated bots masquerading as human users. The system analyzes
        various behavioral patterns including:
        
        - **Click patterns**: Rate and timing of user interactions
        - **Mouse movements**: Trajectory and entropy of cursor movements
        - **Session characteristics**: Duration, navigation depth, and efficiency
        - **Network features**: User agent analysis, IP reputation, and request patterns
        
        ## Features
        
        - **Ensemble Learning**: Combines multiple ML models for robust detection
        - **Real-time Analysis**: Fast prediction for live traffic monitoring
        - **Explainable AI**: Feature importance and prediction explanations
        - **Comprehensive Evaluation**: Security-specific metrics and operational insights
        
        ## Use Cases
        
        - **Web Application Security**: Protect against automated attacks
        - **E-commerce Fraud**: Detect bot-driven account creation and purchases
        - **Content Protection**: Prevent automated scraping and abuse
        - **Analytics Accuracy**: Filter bot traffic from user analytics
        
        ## Technical Details
        
        - **Models**: Random Forest, Gradient Boosting, Logistic Regression
        - **Features**: 20+ behavioral and network features
        - **Evaluation**: Precision@K, ROC AUC, F1 Score, and security metrics
        - **Framework**: Python, scikit-learn, PyTorch, Streamlit
        
        ## Disclaimer
        
        This system is designed for **research and educational purposes only**.
        It should not be used for production security operations without proper
        validation and testing. The synthetic data and models are for demonstration
        purposes and may not reflect real-world bot behavior accurately.
        
        ## Privacy & Ethics
        
        - All IP addresses and user identifiers are hashed for privacy
        - No personal information is stored or transmitted
        - System follows defensive-only principles
        - Respects user privacy and data protection regulations
        """)


if __name__ == "__main__":
    main()
