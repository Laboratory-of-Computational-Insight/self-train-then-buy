"""
Single File Generation Pipeline
This file breaks down the steps from run_exp_hatexplain_trained_batches_2.py into clear, understandable functions.

Usage:
    python data_loading.py [experiment_name]
    
Examples:
    python data_loading.py my_experiment_123
    python data_loading.py hatexplain_custom_run
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]


import os
import sys
import argparse
import math
import pandas as pd
import torch
import numpy as np
from transformers import BertModel, BertTokenizer, BertForSequenceClassification
from sklearn.metrics import roc_auc_score
from bert_training import train_only_and_save, run_with_model


def bernoulli_entropy(p):
    """Compute entropy of a Bernoulli distribution."""
    if p == 0 or p == 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def entropy_difference(p1, p2):
    """
    Calculate:
    (1/2) * (H(p1) + H(p2)) - H((p1 + p2)/2)
    """
    H1 = bernoulli_entropy(p1)
    H2 = bernoulli_entropy(p2)
    p_avg = (p1 + p2) / 2
    H_avg = bernoulli_entropy(p_avg)
    return 0.5 * (H1 + H2) - H_avg


def calculate_das_disagreement(bert_probs, llama_probs, das_method='absolute'):
    """
    Calculate disagreement between BERT and Llama predictions using different methods
    
    Args:
        bert_probs: BERT probability predictions
        llama_probs: Llama probability predictions
        das_method: Method for calculating disagreement
                   - 'absolute': |bert_prob - llama_prob| (default)
                   - 'entropy': Entropy-based disagreement measure
                   - 'squared': (bert_prob - llama_prob)^2
                   - 'kl_divergence': KL divergence between distributions
    
    Returns:
        np.array: Disagreement scores
    """
    if das_method == 'absolute':
        return np.abs(bert_probs - llama_probs)
    
    elif das_method == 'entropy':
        return np.array([entropy_difference(bp, lp) for bp, lp in zip(bert_probs, llama_probs)])
    
    elif das_method == 'squared':
        return (bert_probs - llama_probs) ** 2
    
    elif das_method == 'kl_divergence':
        # KL divergence between two Bernoulli distributions
        kl_divs = []
        for bp, lp in zip(bert_probs, llama_probs):
            # Avoid log(0) by adding small epsilon
            eps = 1e-8
            bp = max(min(bp, 1-eps), eps)
            lp = max(min(lp, 1-eps), eps)
            
            # KL(P||Q) = p*log(p/q) + (1-p)*log((1-p)/(1-q))
            kl1 = bp * math.log(bp / lp) + (1 - bp) * math.log((1 - bp) / (1 - lp))
            kl2 = lp * math.log(lp / bp) + (1 - lp) * math.log((1 - lp) / (1 - bp))
            # Symmetric KL divergence
            kl_divs.append((kl1 + kl2) / 2)
        return np.array(kl_divs)
    
    else:
        raise ValueError(f"Unknown DAS method: {das_method}. Choose from: 'absolute', 'entropy', 'squared', 'kl_divergence'")


def load_and_merge_data(dataset="hatexplain", dataset_path='hateval_100625_run_run'):
    """
    Step 1: Load BERT and Llama predictions and merge them
    
    Args:
        dataset: Dataset name ('hatexplain', 'davidson', or 'hateval')
        dataset_path: Custom path pattern for pre-combined datasets (for hateval)
                     e.g., 'hateval_100625_run_run' will load:
                     - hateval_100625_run_run_train.csv
                     - hateval_100625_run_run_val.csv
                     - hateval_100625_run_run_test.csv
    
    Returns:
        pd.DataFrame: Merged dataset with renamed columns
    """
    print("Step 1: Loading and merging data...")

    # run25 robustness switch: LABELER env picks the LLM labeler ('llama'=original LLaMA-2 => unchanged).
    # 'llama3'/'gemma'/'gemma3' swap only the LLaMA-side files; BERT (M0) probs are identical.
    labeler = os.environ.get('LABELER', 'llama')
    if labeler != 'llama':
        print(f"  [LABELER={labeler}] using alternate LLM-labeler inputs (BERT unchanged)")
        if dataset == 'hateval':
            dataset_path = f'hateval_{labeler}_run_run'

    if dataset == "hateval" and dataset_path:
        # Load pre-combined hateval dataset from separate train/val/test files
        print(f"Loading hateval dataset from: data/full/{dataset_path}_*.csv")
        
        train_data = pd.read_csv(f"data/full/{dataset_path}_train.csv")
        val_data = pd.read_csv(f"data/full/{dataset_path}_val.csv")
        test_data = pd.read_csv(f"data/full/{dataset_path}_test.csv")
        
        # Combine all splits
        exp_data = pd.concat([train_data, val_data, test_data], ignore_index=True)
        
        # Check if columns are already in correct format
        if 'bert_prob_0' in exp_data.columns and 'llama_prob_0' in exp_data.columns:
            print(f"Data already in correct format (columns: {list(exp_data.columns)})")
        else:
            raise ValueError(f"Expected columns not found. Available columns: {list(exp_data.columns)}")
        
    else:
        # Load hatexplain or davidson dataset (original format with separate bert and llama files)
        bert_data = pd.read_csv(f"data/full/{dataset}_labeled_bert.csv")
        _llama_file = (f"log_2_llama_{dataset}_labeled.csv" if labeler == 'llama'
                       else f"log_2_{labeler}_{dataset}_labeled.csv")
        llama_data = pd.read_csv(f"data/full/{_llama_file}")
        
        # Merge on 'data' column
        exp_data = llama_data.merge(
            bert_data[["data", "probability_class_0", "probability_class_1", "predicted_label"]], 
            on='data', 
            how='left'
        )
        
        # Select and rename columns
        exp_data = exp_data[[
            "data", "label", "split", "prob_log_0", "prob_log_1", 
            "probability_class_0", "probability_class_1", "predicted_label", "label_log"
        ]]
        
        exp_data = exp_data.rename(columns={
            "probability_class_0": "bert_prob_0", 
            "probability_class_1": "bert_prob_1", 
            "prob_log_0": "llama_prob_0", 
            "prob_log_1": "llama_prob_1", 
            "predicted_label": "bert_pred", 
            "label_log": "llama_pred"
        })
    
    print(f"Data loaded: {len(exp_data)} total samples")
    print(f"Splits - Train: {len(exp_data[exp_data['split']=='train'])}, Val: {len(exp_data[exp_data['split']=='val'])}, Test: {len(exp_data[exp_data['split']=='test'])}")
    return exp_data


def split_and_prepare_datasets(exp_data, train_sample_size=None, random_state=42):
    """
    Step 2: Split data and add predicted labels
    
    Args:
        exp_data: Merged dataset
        train_sample_size: Number of training samples to use (None = use all training data)
        random_state: Random seed for reproducibility
        
    Returns:
        tuple: (train_set, val_set, test_set)
    """
    print("Step 2: Splitting and preparing datasets...")
    
    # Split by existing 'split' column
    test_set = exp_data[exp_data['split'] == 'test'].copy()
    val_set = exp_data[exp_data['split'] == 'val'].copy()
    
    # Get training set - use all if train_sample_size is None or exceeds available
    train_data = exp_data[exp_data['split'] == 'train'].copy()
    if train_sample_size is None:
        train_set = train_data.reset_index(drop=True)
    elif train_sample_size >= len(train_data):
        print(f"  Requested train_sample_size={train_sample_size} >= available={len(train_data)}, using all training data")
        train_set = train_data.reset_index(drop=True)
    else:
        train_set = train_data.sample(
            n=train_sample_size, random_state=random_state
        ).reset_index(drop=True)
    
    # Add predicted labels using 0.5 threshold
    for dataset in [val_set, test_set, train_set]:
        dataset['llama_pred'] = (dataset['llama_prob_1'] > 0.5).astype(int)
    
    print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")
    return train_set, val_set, test_set


def calculate_das_scores(val_set, das_method='absolute'):
    """
    Step 3: Calculate DAS (Disagreement-Agreement Scores)
    
    Args:
        val_set: Validation dataset
        das_method: Method for calculating disagreement
                   - 'absolute': |bert_prob - llama_prob| (default)
                   - 'entropy': Entropy-based disagreement measure
                   - 'squared': (bert_prob - llama_prob)^2
                   - 'kl_divergence': KL divergence between distributions
        
    Returns:
        pd.DataFrame: Validation set with DAS scores added
    """
    print(f"Step 3: Calculating DAS scores (method: {das_method})...")
    
    val_set = val_set.copy()
    
    # Calculate disagreement between BERT and Llama predictions
    bert_p = val_set["bert_prob_1"].values
    llama_p = val_set["llama_prob_1"].values
    disagreement = calculate_das_disagreement(bert_p, llama_p, das_method)
    
    # DAS = 1 - disagreement (higher values = more agreement)
    val_set['DAS'] = 1 - disagreement
    
    print(f"DAS scores calculated. Mean DAS: {val_set['DAS'].mean():.3f}, Method: {das_method}")
    return val_set


def extract_uncertainty_group(val_set, extract_uncertainty=True, prob_threshold_low=0.3, prob_threshold_high=0.7):
    """
    Step 4: Extract uncertainty group and clean validation set (ADJUSTABLE)
    
    Args:
        val_set: Validation set with DAS scores
        extract_uncertainty: If True, extract uncertainty group; if False, skip this step
        prob_threshold_low: Lower probability threshold for uncertainty
        prob_threshold_high: Higher probability threshold for uncertainty
        
    Returns:
        tuple: (cleaned_val_set, uncertainty_group)
    """
    if not extract_uncertainty:
        print("Step 4: Skipping uncertainty group extraction...")
        # Return original validation set and empty uncertainty group
        empty_uncertainty = pd.DataFrame(columns=val_set.columns)
        return val_set.copy(), empty_uncertainty
    
    print("Step 4: Extracting uncertainty group...")
    
    # Create uncertainty mask (both models uncertain)
    mask = (
        (val_set['llama_prob_1'] > prob_threshold_low) & 
        (val_set['llama_prob_1'] < prob_threshold_high) &
        (val_set['bert_prob_1'] > prob_threshold_low) & 
        (val_set['bert_prob_1'] < prob_threshold_high)
    )
    
    uncertainty_group = val_set[mask].copy()
    cleaned_val_set = val_set.drop(uncertainty_group.index).reset_index(drop=True)
    
    print(f"Uncertainty group: {len(uncertainty_group)} samples")
    print(f"Cleaned validation set: {len(cleaned_val_set)} samples")
    
    return cleaned_val_set, uncertainty_group


def create_agreement_disagreement_sets(val_set):
    """
    Step 5: Create agreement and disagreement sets
    
    Args:
        val_set: Cleaned validation set
        
    Returns:
        tuple: (disagreement_set, agreement_set)
    """
    print("Step 5: Creating agreement and disagreement sets...")
    
    # Split based on prediction agreement
    disagreement_set = val_set[val_set['bert_pred'] != val_set['llama_pred']].copy()
    agreement_set = val_set[val_set['bert_pred'] == val_set['llama_pred']].copy()
    
    # Sort by DAS scores (highest agreement first)
    disagreement_set = disagreement_set.sort_values(by='DAS', ascending=False)
    agreement_set = agreement_set.sort_values(by='DAS', ascending=False)
    
    print(f"Disagreement set: {len(disagreement_set)} samples")
    print(f"Agreement set: {len(agreement_set)} samples")
    
    return disagreement_set, agreement_set


def alternate_labels_batches(df, train_set, batch_size=64, label_column='label'):
    """
    Step 6: Create balanced batches based on training set label distribution
    
    Args:
        df: DataFrame to be balanced
        train_set: Training set to sample from for label distribution
        batch_size: Size of each batch
        label_column: Column name for labels
        
    Returns:
        tuple: (balanced_df, remaining_samples)
    """
    # Separate df by labels
    df_label_1 = df[df[label_column] == 1].reset_index(drop=True)
    df_label_0 = df[df[label_column] == 0].reset_index(drop=True)
    
    interleaved = []
    idx_1 = 0
    idx_0 = 0
    total_1 = len(df_label_1)
    total_0 = len(df_label_0)
    
    train_set_copy = train_set.copy()
    
    while True:
        # Sample batch from training set to determine label distribution
        if len(train_set_copy) < batch_size:
            break
            
        train_batch = train_set_copy.sample(n=batch_size, replace=False)
        train_set_copy = train_set_copy.drop(train_batch.index)
        
        # Get label counts from training batch
        label_counts = train_batch[label_column].value_counts()
        count_1 = label_counts.get(1, 0)
        count_0 = label_counts.get(0, 0)
        
        # Check if we have enough samples
        if (total_1 - idx_1) < count_1 or (total_0 - idx_0) < count_0:
            break
        
        # Create balanced batch
        batch_records = []
        if count_1 > 0:
            selected_1 = df_label_1.iloc[idx_1:idx_1+count_1]
            batch_records.extend(selected_1.to_dict('records'))
            idx_1 += count_1
        if count_0 > 0:
            selected_0 = df_label_0.iloc[idx_0:idx_0+count_0]
            batch_records.extend(selected_0.to_dict('records'))
            idx_0 += count_0
            
        if batch_records:
            np.random.shuffle(batch_records)
            interleaved.extend(batch_records)
    
    # Handle remaining samples
    remaining_1 = df_label_1.iloc[idx_1:] if idx_1 < total_1 else pd.DataFrame(columns=df_label_1.columns)
    remaining_0 = df_label_0.iloc[idx_0:] if idx_0 < total_0 else pd.DataFrame(columns=df_label_0.columns)
    remaining = pd.concat([remaining_1, remaining_0], ignore_index=True)
    
    # Create final dataframe
    if interleaved:
        balanced_df = pd.DataFrame(interleaved).reset_index(drop=True)
    else:
        balanced_df = pd.DataFrame()
    
    return balanced_df, remaining


def balance_all_data_approximate(df, train_set, batch_size=64, label_column='label'):
    """
    Create balanced batches using ALL samples from df (no samples left out)
    Each batch is approximately balanced based on training set label distribution
    
    Args:
        df: DataFrame to be balanced (already sorted by DAS or other criteria)
        train_set: Training set to sample from for label distribution
        batch_size: Size of each batch (default: 64)
        label_column: Column name for labels
        
    Returns:
        pd.DataFrame: Balanced dataframe with all samples used
    """
    print(f"Balancing all {len(df)} samples with approximate batch balancing...")
    
    # Separate df by labels
    df_label_1 = df[df[label_column] == 1].reset_index(drop=True)
    df_label_0 = df[df[label_column] == 0].reset_index(drop=True)
    
    interleaved = []
    idx_1 = 0
    idx_0 = 0
    total_1 = len(df_label_1)
    total_0 = len(df_label_0)
    
    train_set_copy = train_set.copy()
    
    # Process batches while respecting training set distribution
    while idx_1 < total_1 or idx_0 < total_0:
        # Sample batch from training set to determine label distribution
        if len(train_set_copy) < batch_size:
            # Reset training set copy when exhausted
            train_set_copy = train_set.copy()
            
        train_batch = train_set_copy.sample(n=min(batch_size, len(train_set_copy)), replace=False)
        train_set_copy = train_set_copy.drop(train_batch.index)
        
        # Get label counts from training batch
        label_counts = train_batch[label_column].value_counts()
        count_1_desired = label_counts.get(1, 0)
        count_0_desired = label_counts.get(0, 0)
        
        # Adjust counts based on remaining samples
        remaining_1 = total_1 - idx_1
        remaining_0 = total_0 - idx_0
        
        # If we're running low on one label, adjust the distribution
        count_1 = min(count_1_desired, remaining_1)
        count_0 = min(count_0_desired, remaining_0)
        
        # If one label is exhausted, fill batch with the other label
        total_in_batch = count_1 + count_0
        if total_in_batch < batch_size:
            if remaining_1 > count_1:
                count_1 = min(batch_size - count_0, remaining_1)
            elif remaining_0 > count_0:
                count_0 = min(batch_size - count_1, remaining_0)
        
        # Create balanced batch
        batch_records = []
        if count_1 > 0:
            selected_1 = df_label_1.iloc[idx_1:idx_1+count_1]
            batch_records.extend(selected_1.to_dict('records'))
            idx_1 += count_1
        if count_0 > 0:
            selected_0 = df_label_0.iloc[idx_0:idx_0+count_0]
            batch_records.extend(selected_0.to_dict('records'))
            idx_0 += count_0
            
        if batch_records:
            np.random.shuffle(batch_records)
            interleaved.extend(batch_records)
    
    # Create final dataframe
    balanced_df = pd.DataFrame(interleaved).reset_index(drop=True)
    
    # Verify all samples are used
    assert len(balanced_df) == len(df), f"Sample count mismatch: {len(balanced_df)} != {len(df)}"
    
    print(f"✅ All {len(balanced_df)} samples balanced into ~{len(balanced_df)//batch_size} batches")
    return balanced_df


def balance_labels_without_ground_truth(df, train_set, batch_size=64, 
                                        bert_pred_column='bert_pred', 
                                        llama_pred_column='llama_pred',
                                        consensus_strategy='majority',
                                        confidence_weighted=False):
    """
    Balance labels using only model predictions (BERT and Llama) without ground truth labels.
    
    This function creates balanced batches by using predicted labels from BERT and Llama models
    instead of true labels. It can combine predictions using different strategies.
    
    Args:
        df: DataFrame to be balanced (must contain bert_pred and llama_pred columns)
        train_set: Training set to sample from for label distribution
        batch_size: Size of each batch
        bert_pred_column: Column name for BERT predictions (default: 'bert_pred')
        llama_pred_column: Column name for Llama predictions (default: 'llama_pred')
        consensus_strategy: How to combine model predictions
                          - 'majority': Use majority vote (if tied, use BERT)
                          - 'bert': Use only BERT predictions
                          - 'llama': Use only Llama predictions
                          - 'conservative': Label as 1 only if both models agree on 1
                          - 'liberal': Label as 1 if either model predicts 1
        confidence_weighted: If True, weight by model confidence (bert_prob_1, llama_prob_1)
                           Only applicable for 'majority' strategy
        
    Returns:
        tuple: (balanced_df, remaining_samples)
    """
    df = df.copy()
    
    # Create pseudo-label based on strategy
    if consensus_strategy == 'bert':
        df['pseudo_label'] = df[bert_pred_column]
    
    elif consensus_strategy == 'llama':
        df['pseudo_label'] = df[llama_pred_column]
    
    elif consensus_strategy == 'conservative':
        # Label as 1 only if both models agree on 1
        df['pseudo_label'] = ((df[bert_pred_column] == 1) & (df[llama_pred_column] == 1)).astype(int)
    
    elif consensus_strategy == 'liberal':
        # Label as 1 if either model predicts 1
        df['pseudo_label'] = ((df[bert_pred_column] == 1) | (df[llama_pred_column] == 1)).astype(int)
    
    elif consensus_strategy == 'majority':
        if confidence_weighted and 'bert_prob_1' in df.columns and 'llama_prob_1' in df.columns:
            # Weighted voting based on confidence
            df['pseudo_label'] = ((df['bert_prob_1'] + df['llama_prob_1']) / 2 > 0.5).astype(int)
        else:
            # Simple majority vote (if tied, use BERT prediction)
            df['pseudo_label'] = df[bert_pred_column]
            # Update only when both agree
            df.loc[df[bert_pred_column] == df[llama_pred_column], 'pseudo_label'] = df[bert_pred_column]
    
    else:
        raise ValueError(f"Unknown consensus_strategy: {consensus_strategy}")
    
    # Separate df by pseudo labels
    df_label_1 = df[df['pseudo_label'] == 1].reset_index(drop=True)
    df_label_0 = df[df['pseudo_label'] == 0].reset_index(drop=True)
    
    interleaved = []
    idx_1 = 0
    idx_0 = 0
    total_1 = len(df_label_1)
    total_0 = len(df_label_0)
    
    train_set_copy = train_set.copy()
    
    # Use predicted labels from train_set if available, otherwise use true labels
    if bert_pred_column in train_set_copy.columns:
        # Create pseudo-label for train_set using same strategy
        if consensus_strategy == 'bert':
            train_label_column = bert_pred_column
        elif consensus_strategy == 'llama':
            train_label_column = llama_pred_column
        else:
            # For other strategies, create pseudo_label in train_set
            if consensus_strategy == 'conservative':
                train_set_copy['pseudo_label'] = ((train_set_copy[bert_pred_column] == 1) & 
                                                   (train_set_copy[llama_pred_column] == 1)).astype(int)
            elif consensus_strategy == 'liberal':
                train_set_copy['pseudo_label'] = ((train_set_copy[bert_pred_column] == 1) | 
                                                   (train_set_copy[llama_pred_column] == 1)).astype(int)
            elif consensus_strategy == 'majority':
                if confidence_weighted and 'bert_prob_1' in train_set_copy.columns and 'llama_prob_1' in train_set_copy.columns:
                    train_set_copy['pseudo_label'] = ((train_set_copy['bert_prob_1'] + train_set_copy['llama_prob_1']) / 2 > 0.5).astype(int)
                else:
                    train_set_copy['pseudo_label'] = train_set_copy[bert_pred_column]
                    train_set_copy.loc[train_set_copy[bert_pred_column] == train_set_copy[llama_pred_column], 
                                      'pseudo_label'] = train_set_copy[bert_pred_column]
            train_label_column = 'pseudo_label'
    else:
        # Fallback to true labels if predictions not available
        train_label_column = 'label'
    
    while True:
        # Sample batch from training set to determine label distribution
        if len(train_set_copy) < batch_size:
            break
            
        train_batch = train_set_copy.sample(n=batch_size, replace=False)
        train_set_copy = train_set_copy.drop(train_batch.index)
        
        # Get label counts from training batch using pseudo labels
        label_counts = train_batch[train_label_column].value_counts()
        count_1 = label_counts.get(1, 0)
        count_0 = label_counts.get(0, 0)
        
        # Check if we have enough samples
        if (total_1 - idx_1) < count_1 or (total_0 - idx_0) < count_0:
            break
        
        # Create balanced batch
        batch_records = []
        if count_1 > 0:
            selected_1 = df_label_1.iloc[idx_1:idx_1+count_1]
            batch_records.extend(selected_1.to_dict('records'))
            idx_1 += count_1
        if count_0 > 0:
            selected_0 = df_label_0.iloc[idx_0:idx_0+count_0]
            batch_records.extend(selected_0.to_dict('records'))
            idx_0 += count_0
            
        if batch_records:
            np.random.shuffle(batch_records)
            interleaved.extend(batch_records)
    
    # Handle remaining samples
    remaining_1 = df_label_1.iloc[idx_1:] if idx_1 < total_1 else pd.DataFrame(columns=df_label_1.columns)
    remaining_0 = df_label_0.iloc[idx_0:] if idx_0 < total_0 else pd.DataFrame(columns=df_label_0.columns)
    remaining = pd.concat([remaining_1, remaining_0], ignore_index=True)
    
    # Create final dataframe
    if interleaved:
        balanced_df = pd.DataFrame(interleaved).reset_index(drop=True)
    else:
        balanced_df = pd.DataFrame()
    
    # Remove pseudo_label column from output
    if 'pseudo_label' in balanced_df.columns:
        balanced_df = balanced_df.drop(columns=['pseudo_label'])
    if 'pseudo_label' in remaining.columns:
        remaining = remaining.drop(columns=['pseudo_label'])
    
    return balanced_df, remaining


def balance_all_data_by_ratio(df, batch_size=64, label_column='label', target_ratio=0.5):
    """
    Balance all data into batches with approximate balance, ensuring no samples are left out.
    Uses a fixed target_ratio instead of sampling from training set.
    
    This method distributes ALL samples across batches while maintaining approximate balance
    in each batch. Unlike alternate_labels_batches, this ensures no remaining samples.
    
    Strategy:
    1. Calculate total batches needed to include all samples
    2. Calculate ideal label distribution per batch based on target_ratio
    3. Distribute samples to achieve target ratio while using all data
    
    Args:
        df: DataFrame to be balanced (must contain label_column)
        batch_size: Size of each batch
        label_column: Column name for labels (or predicted labels)
        target_ratio: Target ratio of label_1 samples per batch (default: 0.5 for 50/50)
        
    Returns:
        pd.DataFrame: Balanced dataset with all samples included
    """
    df = df.copy().reset_index(drop=True)
    
    # Separate by labels
    df_label_1 = df[df[label_column] == 1].reset_index(drop=True)
    df_label_0 = df[df[label_column] == 0].reset_index(drop=True)
    
    total_1 = len(df_label_1)
    total_0 = len(df_label_0)
    total_samples = total_1 + total_0
    
    if total_samples == 0:
        return pd.DataFrame()
    
    # Calculate number of batches needed
    num_batches = math.ceil(total_samples / batch_size)
    
    # Calculate ideal distribution
    # Target: each batch should have approximately (batch_size * target_ratio) label_1 samples
    target_1_per_batch = int(batch_size * target_ratio)
    target_0_per_batch = batch_size - target_1_per_batch
    
    # Calculate how many samples of each label we should use per batch on average
    avg_1_per_batch = total_1 / num_batches
    avg_0_per_batch = total_0 / num_batches
    
    # Create batches
    batches = []
    idx_1 = 0
    idx_0 = 0
    
    for batch_idx in range(num_batches):
        batch_records = []
        
        # Calculate how many samples of each label to include in this batch
        # We want to balance between target ratio and using all available data
        remaining_1 = total_1 - idx_1
        remaining_0 = total_0 - idx_0
        remaining_batches = num_batches - batch_idx
        
        # For the last batch, take whatever is left
        if batch_idx == num_batches - 1:
            count_1 = remaining_1
            count_0 = remaining_0
        else:
            # Calculate counts to maintain approximate balance
            # Try to get close to target ratio, but ensure we'll use all data
            ideal_1 = min(target_1_per_batch, remaining_1)
            ideal_0 = min(target_0_per_batch, remaining_0)
            
            # Adjust if we need to speed up or slow down consumption of either label
            expected_1_remaining = remaining_1 - ideal_1
            expected_0_remaining = remaining_0 - ideal_0
            
            # If we're going to run out of one label, take more of it now
            if expected_1_remaining < avg_1_per_batch * (remaining_batches - 1):
                # We need to take more label_1 samples
                count_1 = min(remaining_1, int(avg_1_per_batch) + 1)
            else:
                count_1 = ideal_1
            
            if expected_0_remaining < avg_0_per_batch * (remaining_batches - 1):
                # We need to take more label_0 samples
                count_0 = min(remaining_0, int(avg_0_per_batch) + 1)
            else:
                count_0 = ideal_0
            
            # Ensure batch size is approximately correct (allow some flexibility in last batches)
            current_batch_size = count_1 + count_0
            if current_batch_size < batch_size and batch_idx < num_batches - 2:
                # We have room to add more samples
                deficit = batch_size - current_batch_size
                # Add from whichever label has more remaining
                if remaining_1 - count_1 > remaining_0 - count_0:
                    count_1 = min(count_1 + deficit, remaining_1)
                else:
                    count_0 = min(count_0 + deficit, remaining_0)
        
        # Add samples to batch
        if count_1 > 0:
            selected_1 = df_label_1.iloc[idx_1:idx_1+count_1]
            batch_records.extend(selected_1.to_dict('records'))
            idx_1 += count_1
        
        if count_0 > 0:
            selected_0 = df_label_0.iloc[idx_0:idx_0+count_0]
            batch_records.extend(selected_0.to_dict('records'))
            idx_0 += count_0
        
        # Shuffle within batch
        if batch_records:
            np.random.shuffle(batch_records)
            batches.extend(batch_records)
    
    # Create final dataframe
    balanced_df = pd.DataFrame(batches).reset_index(drop=True)
    
    # Verify we used all samples
    assert len(balanced_df) == total_samples, f"Sample count mismatch: {len(balanced_df)} != {total_samples}"
    
    return balanced_df


def balance_all_data_with_predictions(df, batch_size=64, 
                                     bert_pred_column='bert_pred',
                                     llama_pred_column='llama_pred',
                                     consensus_strategy='majority',
                                     confidence_weighted=False,
                                     target_ratio=0.5):
    """
    Balance all data using model predictions without ground truth, ensuring no remaining samples.
    
    Combines balance_labels_without_ground_truth and balance_all_data_approximate approaches
    to create pseudo-labels from predictions and then balance all data into batches.
    
    Args:
        df: DataFrame to be balanced (must contain bert_pred and llama_pred columns)
        batch_size: Size of each batch
        bert_pred_column: Column name for BERT predictions (default: 'bert_pred')
        llama_pred_column: Column name for Llama predictions (default: 'llama_pred')
        consensus_strategy: How to combine model predictions
                          - 'majority': Use majority vote (if tied, use BERT)
                          - 'bert': Use only BERT predictions
                          - 'llama': Use only Llama predictions
                          - 'conservative': Label as 1 only if both models agree on 1
                          - 'liberal': Label as 1 if either model predicts 1
        confidence_weighted: If True, weight by model confidence (bert_prob_1, llama_prob_1)
        target_ratio: Target ratio of label_1 samples per batch (default: 0.5)
        
    Returns:
        pd.DataFrame: Balanced dataset with all samples included
    """
    df = df.copy()
    
    # Create pseudo-label based on strategy
    if consensus_strategy == 'bert':
        df['pseudo_label'] = df[bert_pred_column]
    
    elif consensus_strategy == 'llama':
        df['pseudo_label'] = df[llama_pred_column]
    
    elif consensus_strategy == 'conservative':
        df['pseudo_label'] = ((df[bert_pred_column] == 1) & (df[llama_pred_column] == 1)).astype(int)
    
    elif consensus_strategy == 'liberal':
        df['pseudo_label'] = ((df[bert_pred_column] == 1) | (df[llama_pred_column] == 1)).astype(int)
    
    elif consensus_strategy == 'majority':
        if confidence_weighted and 'bert_prob_1' in df.columns and 'llama_prob_1' in df.columns:
            df['pseudo_label'] = ((df['bert_prob_1'] + df['llama_prob_1']) / 2 > 0.5).astype(int)
        else:
            df['pseudo_label'] = df[bert_pred_column]
            df.loc[df[bert_pred_column] == df[llama_pred_column], 'pseudo_label'] = df[bert_pred_column]
    
    else:
        raise ValueError(f"Unknown consensus_strategy: {consensus_strategy}")
    
    # Use balance_all_data_by_ratio with pseudo labels
    balanced_df = balance_all_data_by_ratio(df, batch_size, label_column='pseudo_label', target_ratio=target_ratio)
    
    # Remove pseudo_label column from output
    if 'pseudo_label' in balanced_df.columns:
        balanced_df = balanced_df.drop(columns=['pseudo_label'])
    
    return balanced_df


def balance_and_prepare_experimental_sets(disagreement_set, agreement_set, val_set, train_set, use_batch_balancing=True, batch_size=64, curriculum_strategy='agreement_first', use_all_data_balancing=False):
    """
    Step 6-7: Balance sets and prepare experimental datasets (ADJUSTABLE)
    
    Args:
        disagreement_set: Sorted disagreement samples
        agreement_set: Sorted agreement samples
        val_set: Original validation set (for baseline)
        train_set: Training set (for label distribution)
        use_batch_balancing: If True, use batch balancing; if False, use simple concatenation
        batch_size: Batch size for balancing
        curriculum_strategy: 'agreement_first' (default) or 'das_only'
                           - 'agreement_first': Agreement samples first, then disagreement samples
                           - 'das_only': All samples ordered purely by DAS scores
        use_all_data_balancing: If True, use balance_all_data_approximate to ensure all samples are used
        
    Returns:
        tuple: (curriculum_df, base_df)
    """
    if not use_batch_balancing:
        print(f"Step 6-7: Preparing experimental sets (without batch balancing, strategy: {curriculum_strategy})...")
        
        if curriculum_strategy == 'das_only':
            # DAS-only strategy: combine and sort all samples by DAS
            combined_samples = pd.concat([disagreement_set, agreement_set], ignore_index=True)
            curriculum_df = combined_samples.sort_values(by='DAS', ascending=False).reset_index(drop=True)
            
            print(f"Experimental sets prepared (DAS-only ordering):")
            print(f"- Curriculum: {len(curriculum_df)} samples (ordered by DAS scores)")
        else:
            # Agreement-first strategy (default): take equal sizes
            min_length = min(len(disagreement_set), len(agreement_set))
            sorted_disagreements = disagreement_set.head(min_length).reset_index(drop=True)
            sorted_agreements = agreement_set.head(min_length).reset_index(drop=True)
            
            # Create experimental datasets
            # Curriculum: Agreement first, then disagreement
            curriculum_df = pd.concat([sorted_agreements, sorted_disagreements], ignore_index=True)
            
            print(f"Experimental sets prepared (agreement-first ordering):")
            print(f"- Curriculum: {len(curriculum_df)} samples (agreement first, then disagreement)")
        
        # Baseline: Same samples as curriculum but in random order
        base_df = curriculum_df.sample(frac=1).reset_index(drop=True)
        print(f"- Baseline: {len(base_df)} samples (same samples, random order)")
        
        return curriculum_df, base_df
    
    # Use all-data balancing method if requested
    if use_all_data_balancing:
        print(f"Step 6-7: Balancing with ALL DATA method (strategy: {curriculum_strategy})...")
        
        if curriculum_strategy == 'das_only':
            # DAS-only strategy: combine all samples and sort by DAS
            combined_samples = pd.concat([disagreement_set, agreement_set], ignore_index=True)
            combined_sorted = combined_samples.sort_values(by='DAS', ascending=False).reset_index(drop=True)
            
            # Apply all-data balancing
            curriculum_df = balance_all_data_by_ratio(combined_sorted, batch_size, label_column='label')
            
            print(f"Experimental sets prepared (DAS-only ordering with all-data balancing):")
            print(f"- Curriculum: {len(curriculum_df)} samples (ordered by DAS scores, ALL DATA USED)")
        else:
            # Agreement-first strategy: combine agreement first, then disagreement
            combined_ordered = pd.concat([agreement_set, disagreement_set], ignore_index=True)
            
            # Apply all-data balancing
            curriculum_df = balance_all_data_by_ratio(combined_ordered, batch_size, label_column='label')
            
            print(f"Experimental sets prepared (agreement-first ordering with all-data balancing):")
            print(f"- Curriculum: {len(curriculum_df)} samples (agreement first, then disagreement, ALL DATA USED)")
        
        # Baseline: Same samples as curriculum but in random order
        base_df = curriculum_df.sample(frac=1).reset_index(drop=True)
        print(f"- Baseline: {len(base_df)} samples (same samples, random order)")
        
        return curriculum_df, base_df
    
    print(f"Step 6-7: Balancing and preparing experimental sets (with batch balancing, strategy: {curriculum_strategy})...")
    
    if curriculum_strategy == 'das_only':
        # DAS-only strategy: combine all samples and sort by DAS, then apply batch balancing using ALL data
        combined_samples = pd.concat([disagreement_set, agreement_set], ignore_index=True)
        combined_sorted = combined_samples.sort_values(by='DAS', ascending=False).reset_index(drop=True)
        
        # Apply batch-based balancing to the DAS-sorted combined set (uses ALL samples)
        curriculum_df = balance_all_data_approximate(combined_sorted, train_set, batch_size)
        
        print(f"Experimental sets prepared (DAS-only ordering with batch balancing):")
        print(f"- Curriculum: {len(curriculum_df)} samples (ALL samples, ordered by DAS scores, batch balanced)")
    else:
        # Agreement-first strategy (default): apply batch balancing separately, then combine
        sorted_disagreements_full, _ = alternate_labels_batches(
            disagreement_set, train_set, batch_size
        )
        sorted_agreements_full, _ = alternate_labels_batches(
            agreement_set, train_set, batch_size
        )
        
        # Make sets same size
        min_length = min(len(sorted_disagreements_full), len(sorted_agreements_full))
        sorted_disagreements = sorted_disagreements_full.head(min_length).reset_index(drop=True)
        sorted_agreements = sorted_agreements_full.head(min_length).reset_index(drop=True)
        
        # Create experimental datasets
        # Curriculum: Agreement first, then disagreement
        curriculum_df = pd.concat([sorted_agreements, sorted_disagreements], ignore_index=True)
        
        print(f"Experimental sets prepared (agreement-first ordering with batch balancing):")
        print(f"- Curriculum: {len(curriculum_df)} samples (agreement first, then disagreement, batch balanced)")

    # Baseline: Same samples as curriculum but in random order
    base_df = curriculum_df.sample(frac=1).reset_index(drop=True)
    print(f"- Baseline: {len(base_df)} samples (same samples, random order)")
    
    return curriculum_df, base_df


def train_model_and_run_experiments(name, train_set, curriculum_df, base_df, test_set, num_iterations=1):
    """
    Step 8: Train model and run experiments
    
    Args:
        name: Experiment name
        train_set: Training data
        curriculum_df: Curriculum dataset
        base_df: Baseline dataset (not used, kept for compatibility)
        test_set: Test data
        num_iterations: Number of experimental iterations
        
    Returns:
        list: all_auc_epochs_curriculum
    """
    print("Step 8: Training model and running curriculum experiments...")
    
    # Train and save base model
    model_path = train_only_and_save(name, train_set)
    print(f"Model saved to: {model_path}")
    
    # Storage for results
    all_auc_epochs_curriculum = []
    
    # Run experiments
    for i in range(num_iterations):
        print(f"Running curriculum iteration {i+1}/{num_iterations}")
        
        auc_epochs_curriculum = run_with_model(model_path, curriculum_df, test_set)
        
        all_auc_epochs_curriculum.append(auc_epochs_curriculum)
    
    return all_auc_epochs_curriculum


def save_results_to_single_file(name, all_auc_epochs_curriculum, 
                               curriculum_df, base_df, uncertainty_group, num_iterations=1):
    """
    Step 9: Save results to single file CSV in results directory
    
    Args:
        name: Experiment name
        all_auc_epochs_curriculum: AUC results for curriculum
        curriculum_df: Curriculum dataset (for DAS values)
        base_df: Baseline dataset (not used, kept for compatibility)
        uncertainty_group: Uncertainty samples
        num_iterations: Number of iterations
    """
    print("Step 9: Saving results to results directory...")
    
    # Create results directory if it doesn't exist
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Prepare AUC results (curriculum only)
    columns = {}
    for i in range(num_iterations):
        columns[f"curriculum_{i+1}"] = all_auc_epochs_curriculum[i]
    
    # Safety check: verify all columns have same length
    lengths = [len(v) for v in columns.values()]
    if len(set(lengths)) > 1:
        print(f"⚠️  WARNING: Unexpected size mismatch detected!")
        print(f"Column lengths: {dict(zip(columns.keys(), lengths))}")
        # Pad to same length as safety fallback
        max_len = max(lengths)
        for k in columns:
            if len(columns[k]) < max_len:
                columns[k] = columns[k] + [np.nan] * (max_len - len(columns[k]))
        print(f"✅ Padded all columns to length {max_len}")
    else:
        print(f"✅ All columns have same length: {lengths[0]} (as expected)")
    
    # Define file paths in results directory
    main_results_path = os.path.join(results_dir, f"{name}_single_file.csv")
    das_values_path = os.path.join(results_dir, f"{name}_das_values.csv")
    groups_path = os.path.join(results_dir, f"{name}_groups.csv")
    
    # Save main results
    df_auc = pd.DataFrame(columns)
    df_auc.to_csv(main_results_path, index_label="Batch")
    
    # Save DAS values (curriculum only)
    das_columns = {
        "curriculum_das": curriculum_df['DAS'].tolist()
    }
    
    df_das = pd.DataFrame(das_columns)
    df_das.to_csv(das_values_path, index_label="Index")
    
    # Save group information
    df_groups = pd.DataFrame([{
        "curriculum": len(curriculum_df) // 64,
        "uncertainty": len(uncertainty_group) // 64
    }])
    df_groups.to_csv(groups_path)
    
    print(f"Results saved to {results_dir}:")
    print(f"- {name}_single_file.csv (curriculum AUC results)")
    print(f"- {name}_das_values.csv (DAS scores)")
    print(f"- {name}_groups.csv (group sizes)")


def run_complete_pipeline(dataset="hatexplain", name="hatexplain_batches_200925", 
                         train_sample_size=None, num_iterations=1, batch_size=64,
                         extract_uncertainty=True, use_batch_balancing=True, curriculum_strategy='agreement_first',
                         das_method='absolute', use_all_data_balancing=False, dataset_path=None):
    """
    Complete pipeline to generate single file output
    
    Args:
        dataset: Dataset name ('hatexplain', 'davidson', or 'hateval')
        name: Experiment name
        train_sample_size: Number of training samples (None = use all training data)
        num_iterations: Number of experimental iterations
        batch_size: Batch size for processing
        extract_uncertainty: If True, extract uncertainty group (Step 4)
        use_batch_balancing: If True, use batch balancing (Step 6-7)
        curriculum_strategy: 'agreement_first' (default) or 'das_only'
                           - 'agreement_first': Agreement samples first, then disagreement samples
                           - 'das_only': All samples ordered purely by DAS scores
        das_method: Method for calculating DAS scores
                   - 'absolute': |bert_prob - llama_prob| (default)
                   - 'entropy': Entropy-based disagreement measure
                   - 'squared': (bert_prob - llama_prob)^2
                   - 'kl_divergence': KL divergence between distributions
        use_all_data_balancing: If True, use balance_all_data_approximate (ensures all samples used)
        dataset_path: Custom path pattern for pre-combined datasets (for hateval)
    """
    print(f"=== Starting Complete Pipeline: {name} ===")
    print(f"Configuration:")
    print(f"- Dataset: {dataset}")
    print(f"- Dataset path: {dataset_path if dataset_path else 'default'}")
    print(f"- Training samples: {'All' if train_sample_size is None else train_sample_size}")
    print(f"- Extract uncertainty group: {extract_uncertainty}")
    print(f"- Use batch balancing: {use_batch_balancing}")
    print(f"- Use all-data balancing: {use_all_data_balancing}")
    print(f"- Curriculum strategy: {curriculum_strategy}")
    print(f"- DAS calculation method: {das_method}")
    print()
    
    # Step 1: Load and merge data
    exp_data = load_and_merge_data(dataset, dataset_path)
    
    # Step 2: Split and prepare datasets
    train_set, val_set, test_set = split_and_prepare_datasets(exp_data, train_sample_size)
    
    # Step 3: Calculate DAS scores
    val_set = calculate_das_scores(val_set, das_method)
    
    # Step 4: Extract uncertainty group (ADJUSTABLE)
    val_set, uncertainty_group = extract_uncertainty_group(val_set, extract_uncertainty)
    
    # Step 5: Create agreement/disagreement sets
    disagreement_set, agreement_set = create_agreement_disagreement_sets(val_set)
    
    # Step 6-7: Balance and prepare experimental sets (ADJUSTABLE)
    curriculum_df, base_df = balance_and_prepare_experimental_sets(
        disagreement_set, agreement_set, val_set, train_set, use_batch_balancing, batch_size, curriculum_strategy, use_all_data_balancing
    )
    
    # Step 8: Train model and run experiments
    all_auc_epochs_curriculum = train_model_and_run_experiments(
        name, train_set, curriculum_df, base_df, test_set, num_iterations
    )
    
    # Step 9: Save results
    save_results_to_single_file(
        name, all_auc_epochs_curriculum,
        curriculum_df, base_df, uncertainty_group, num_iterations
    )
    
    print(f"\n=== Pipeline Complete: {name} ===")


def parse_arguments():
    """
    Parse command line arguments
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='Run the single file generation pipeline for curriculum learning experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data_loading.py my_experiment_123
  python data_loading.py hatexplain_custom_run
  python data_loading.py --name my_exp --no-uncertainty --no-balancing
        """
    )
    
    parser.add_argument(
        'name', 
        nargs='?',  # Optional positional argument
        default=None,
        help='Experiment name (default: hatexplain_batches_DDMMYY)'
    )
    
    parser.add_argument(
        '--name', '-n',
        dest='name_flag',
        help='Experiment name (alternative to positional argument)'
    )
    
    parser.add_argument(
        '--dataset', '-d',
        default='hatexplain',
        help='Dataset name (default: hatexplain)'
    )
    
    parser.add_argument(
        '--train-size', '-t',
        type=int,
        default=None,
        help='Number of training samples (default: None = use all training data)'
    )
    
    parser.add_argument(
        '--iterations', '-i',
        type=int,
        default=1,
        help='Number of experimental iterations (default: 1)'
    )
    
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=32,
        help='Batch size for processing (default: 32)'
    )
    
    parser.add_argument(
        '--no-uncertainty',
        action='store_true',
        help='Skip uncertainty group extraction'
    )
    
    parser.add_argument(
        '--no-balancing',
        action='store_true',
        help='Skip batch balancing (use simple concatenation)'
    )
    
    parser.add_argument(
        '--curriculum-strategy', '-cs',
        choices=['agreement_first', 'das_only'],
        default='agreement_first',
        help='Curriculum ordering strategy: agreement_first (default) or das_only'
    )
    
    parser.add_argument(
        '--das-method', '-dm',
        choices=['absolute', 'entropy', 'squared', 'kl_divergence'],
        default='absolute',
        help='DAS calculation method: absolute (default), entropy, squared, or kl_divergence'
    )
    
    parser.add_argument(
        '--use-all-data-balancing',
        action='store_true',
        help='Use balance_all_data_approximate method to ensure all samples are used (no remaining)'
    )
    
    parser.add_argument(
        '--dataset-path', '-p',
        default=None,
        help='Path pattern for pre-combined datasets (e.g., hateval_100625_run_run for hateval)'
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    # Parse command line arguments
    args = parse_arguments()
    
    # Determine experiment name
    experiment_name = args.name or args.name_flag
    if not experiment_name:
        # Generate default name with current date
        from datetime import datetime
        date_str = datetime.now().strftime("%d%m%y")
        experiment_name = f"hatexplain_batches_{date_str}"
    
    print(f"Running pipeline with experiment name: {experiment_name}")
    print(f"Configuration:")
    print(f"- Dataset: {args.dataset}")
    print(f"- Dataset path: {args.dataset_path if args.dataset_path else 'default'}")
    print(f"- Training samples: {'All' if args.train_size is None else args.train_size}")
    print(f"- Iterations: {args.iterations}")
    print(f"- Batch size: {args.batch_size}")
    print(f"- Extract uncertainty: {not args.no_uncertainty}")
    print(f"- Use batch balancing: {not args.no_balancing}")
    print(f"- Use all-data balancing: {args.use_all_data_balancing}")
    print(f"- Curriculum strategy: {args.curriculum_strategy}")
    print(f"- DAS method: {args.das_method}")
    print()
    
    # Run the complete pipeline
    run_complete_pipeline(
        dataset=args.dataset,
        name=experiment_name,
        train_sample_size=args.train_size,
        num_iterations=args.iterations,
        batch_size=args.batch_size,
        extract_uncertainty=not args.no_uncertainty,
        use_batch_balancing=not args.no_balancing,
        curriculum_strategy=args.curriculum_strategy,
        das_method=args.das_method,
        use_all_data_balancing=args.use_all_data_balancing,
        dataset_path=args.dataset_path
    )