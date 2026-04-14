"""
Text-Only Fake Review Classifier
Trains a model using ONLY review content (no behavioral features)
Perfect for anonymous reviews or platforms without user data
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import re
from collections import Counter

def extract_text_features(review_text):
    """
    Extract linguistic and textual features from review content ONLY
    """
    if not isinstance(review_text, str) or len(review_text) == 0:
        review_text = ""
    
    features = {}
    
    # ===== LENGTH FEATURES =====
    features['text_length'] = len(review_text)
    words = review_text.split()
    features['word_count'] = len(words)
    features['avg_word_length'] = np.mean([len(w) for w in words]) if len(words) > 0 else 0
    
    sentences = [s for s in review_text.split('.') if s.strip()]
    features['sentence_count'] = len(sentences)
    features['avg_sentence_length'] = np.mean([len(s.split()) for s in sentences]) if len(sentences) > 0 else 0
    
    # ===== PUNCTUATION FEATURES =====
    features['exclamation_count'] = review_text.count('!')
    features['question_count'] = review_text.count('?')
    features['ellipsis_count'] = review_text.count('...')
    features['exclamation_ratio'] = features['exclamation_count'] / (features['word_count'] + 1)
    features['question_ratio'] = features['question_count'] / (features['word_count'] + 1)
    features['caps_ratio'] = sum(1 for c in review_text if c.isupper()) / (len(review_text) + 1)
    
    # ===== VOCABULARY FEATURES =====
    if len(words) > 0:
        unique_words = set(words)
        features['vocabulary_richness'] = len(unique_words) / len(words)
        features['repetition_rate'] = 1 - (len(unique_words) / len(words))
    else:
        features['vocabulary_richness'] = 0
        features['repetition_rate'] = 0
    
    # ===== SENTIMENT & SUPERLATIVES =====
    words_lower = [w.lower().strip('.,!?;:') for w in words]
    positive_words = {'amazing', 'best', 'great', 'excellent', 'wonderful', 'fantastic', 'awesome', 'love', 'perfect', 'incredible', 'outstanding'}
    negative_words = {'bad', 'worst', 'terrible', 'awful', 'horrible', 'disappointing', 'hate', 'poor', 'awful', 'pathetic'}
    generic_words = {'good', 'nice', 'ok', 'alright', 'fine', 'decent', 'okay', 'food'}
    
    features['positive_word_ratio'] = len([w for w in words_lower if w in positive_words]) / (len(words) + 1)
    features['negative_word_ratio'] = len([w for w in words_lower if w in negative_words]) / (len(words) + 1)
    features['generic_word_ratio'] = len([w for w in words_lower if w in generic_words]) / (len(words) + 1)
    features['superlative_ratio'] = len([w for w in words_lower if w.endswith(('est', 'iest'))]) / (len(words) + 1)
    
    # ===== PRONOUN USAGE =====
    pronouns = {'i': 0, 'we': 0, 'you': 0, 'they': 0, 'me': 0, 'us': 0, 'them': 0}
    for word in words_lower:
        if word in pronouns:
            pronouns[word] += 1
    
    for p in pronouns:
        features[f'pronoun_{p}_ratio'] = pronouns[p] / (len(words) + 1)
    
    # ===== HEDGING & UNCERTAINTY LANGUAGE =====
    hedging = {'maybe', 'might', 'could', 'seems', 'appears', 'somewhat', 'perhaps', 'possibly', 'arguably', 'apparently'}
    features['hedging_ratio'] = len([w for w in words_lower if w in hedging]) / (len(words) + 1)
    
    # ===== SENTIMENT BALANCE =====
    features['sentiment_balance'] = abs(features['positive_word_ratio'] - features['negative_word_ratio'])
    
    # ===== EXTREME LANGUAGE =====
    extreme = {'never', 'always', 'absolutely', 'definitely', 'certainly', 'completely', 'totally', 'literally'}
    features['extreme_ratio'] = len([w for w in words_lower if w in extreme]) / (len(words) + 1)
    
    # ===== COMMON FILLER WORDS =====
    fillers = {'nonetheless', 'furthermore', 'however', 'therefore', 'moreover', 'hence', 'thus'}
    features['filler_ratio'] = len([w for w in words_lower if w in fillers]) / (len(words) + 1)
    
    # ===== CAPS & EMPHASIS =====
    all_caps_words = [w for w in words if w.isupper() and len(w) > 1]
    features['all_caps_word_ratio'] = len(all_caps_words) / (len(words) + 1)
    
    return features


def train_text_only_model(csv_path='df.csv', output_path='text_only_model.pkl'):
    """
    Train text-only fake review detection model
    """
    print("="*80)
    print("Training Text-Only Fake Review Classifier")
    print("="*80)
    
    # Load data
    print("\n📂 Loading dataset...")
    df = pd.read_csv(csv_path)
    print(f"   Loaded {len(df)} reviews")
    
    # Prepare labels
    y = (df['flagged'] == 'Y').astype(int)
    print(f"   Fake reviews: {(y == 1).sum()}")
    print(f"   Genuine reviews: {(y == 0).sum()}")
    
    # Extract text features
    print("\n📝 Extracting text features...")
    text_features_list = []
    for idx, review in enumerate(df['reviewContent']):
        if idx % 100 == 0:
            print(f"   Processing review {idx+1}/{len(df)}")
        features = extract_text_features(str(review))
        text_features_list.append(features)
    
    text_features_df = pd.DataFrame(text_features_list)
    print(f"   Extracted {len(text_features_df.columns)} text features")
    
    # Get SBERT embeddings
    print("\n🧠 Generating SBERT embeddings (384-dim)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    sbert_embeddings = model.encode(df['reviewContent'].values, show_progress_bar=True)
    print(f"   SBERT embeddings shape: {sbert_embeddings.shape}")
    
    # Combine features
    print("\n🔗 Combining text + semantic features...")
    X = np.hstack([
        text_features_df.values,      # Linguistic features
        sbert_embeddings              # SBERT embeddings (384-dim)
    ])
    print(f"   Combined feature matrix shape: {X.shape}")
    print(f"   Total dimensions: {X.shape[1]} (text: {text_features_df.shape[1]}, SBERT: 384)")
    
    # Train-test split
    print("\n✂️  Splitting data (80/20 stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Training set: {X_train.shape[0]} reviews")
    print(f"   Test set: {X_test.shape[0]} reviews")
    
    # Train Random Forest
    print("\n🌲 Training Random Forest (300 trees)...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf_model.fit(X_train, y_train)
    
    # Evaluate
    print("\n📊 Evaluating on test set...")
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   Precision: {precision:.4f} (of predicted fakes, how many are correct)")
    print(f"   Recall:    {recall:.4f} (of actual fakes, how many we caught)")
    print(f"   F1-Score:  {f1:.4f}")
    print(f"   AUC-ROC:   {auc:.4f}")
    
    # Feature importance
    print("\n🎯 Top 10 Most Important Features:")
    feature_names = list(text_features_df.columns) + [f'sbert_{i}' for i in range(384)]
    importances = rf_model.feature_importances_
    top_indices = np.argsort(importances)[-10:][::-1]
    
    for rank, idx in enumerate(top_indices, 1):
        print(f"   {rank}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    # Save model
    print(f"\n💾 Saving model to {output_path}...")
    model_bundle = {
        'model': rf_model,
        'text_feature_names': list(text_features_df.columns),
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }
    joblib.dump(model_bundle, output_path)
    print(f"   ✅ Model saved successfully!")
    
    print("\n" + "="*80)
    print("✨ Text-Only Model Training Complete!")
    print("="*80)
    
    return rf_model, text_features_df.columns


if __name__ == "__main__":
    # Train the model
    from pathlib import Path
    backend_dir = Path(__file__).parent
    
    rf_model, feature_names = train_text_only_model(
        csv_path=str(backend_dir / 'df.csv'),
        output_path=str(backend_dir / 'sbert_textonly_model.pkl')
    )
