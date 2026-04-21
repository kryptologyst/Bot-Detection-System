# Project 904. Bot Detection System - Legacy Implementation
# 
# This file contains the original simple implementation for reference.
# For the modern, comprehensive bot detection system, see the main package
# in the src/ directory and use the training scripts and demo.

import pandas as pd
 
# Simulated session data: one row per user session
data = {
    'SessionID': [1, 2, 3, 4, 5, 6],
    'ClicksPerSecond': [0.5, 1.2, 10.5, 0.7, 12.0, 0.4],
    'PagesVisited': [5, 6, 1, 4, 2, 7],
    'SessionDuration': [300, 250, 20, 270, 15, 310],  # in seconds
    'MouseMovements': [200, 180, 0, 190, 1, 210]       # number of movements
}
 
df = pd.DataFrame(data)
 
# Simple rule-based bot detection
def is_bot(row):
    if row['ClicksPerSecond'] > 5 or row['SessionDuration'] < 30 or row['MouseMovements'] < 5:
        return 1  # bot
    return 0      # human
 
df['IsBot'] = df.apply(is_bot, axis=1)
 
# Show detected bots
print("Bot Detection Report:\n")
print(df[['SessionID', 'ClicksPerSecond', 'SessionDuration', 'MouseMovements', 'IsBot']])

print("\n" + "="*60)
print("LEGACY IMPLEMENTATION - FOR REFERENCE ONLY")
print("="*60)
print("This is the original simple implementation.")
print("For the modern, comprehensive bot detection system:")
print("1. Run: python scripts/train.py")
print("2. Run: streamlit run demo/app.py")
print("3. See README.md for full documentation")
print("="*60)

# Detection Logic:
# High click rate: Bots often click faster than humans.
# Short session duration: Bots complete tasks quickly.
# Little or no mouse movement: Bots don't move cursors like humans.

# Modern Implementation Features:
# - Ensemble ML models (Random Forest, Gradient Boosting, Logistic Regression)
# - 20+ behavioral and network features
# - Real-time detection capabilities
# - Comprehensive evaluation metrics
# - Interactive Streamlit demo
# - Privacy-preserving data handling
# - Security-focused metrics (Precision@K, ROC AUC, etc.)
# - Explainable AI with feature importance
# - Production-ready structure and documentation

