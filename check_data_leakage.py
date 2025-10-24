"""
Script to check for data leakage between victim and adversarial training
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

def check_data_splits(csv_path='api_test.csv'):
    """Check if there's overlap between victim and adversarial training sets"""
    
    # Load data
    df = pd.read_csv(csv_path)
    
    # Get sequences
    api_cols = [col for col in df.columns if col.startswith('t_')]
    sequences = []
    labels = df['label'].values
    
    for idx, row in df.iterrows():
        api_seq = row[api_cols].values
        api_seq = api_seq[~pd.isna(api_seq)].astype(int).tolist()
        sequences.append(tuple(api_seq))  # Use tuple for hashing
    
    # Split 1: For VICTIM models (train_ratio=0.3, val=0.1, test=0.2)
    # Total for victim = 0.3 + 0.1 + 0.3 + 0.1 = 0.8, remaining 0.2 for test
    X_temp, X_test_victim, y_temp, y_test_victim = train_test_split(
        sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Victim uses 30% for training
    relative_val = 0.1 / (0.3 + 0.1)  # 0.25
    X_train_victim, X_val_victim, y_train_victim, y_val_victim = train_test_split(
        X_temp, y_temp, test_size=relative_val, random_state=42, stratify=y_temp
    )
    
    # Split 2: For ADVERSARIAL system (same splits from load_data)
    # Should use DIFFERENT 30% for training!
    X_temp2, X_test_adv, y_temp2, y_test_adv = train_test_split(
        sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    X_train_adv, X_val_adv, y_train_adv, y_val_adv = train_test_split(
        X_temp2, y_temp2, test_size=relative_val, random_state=42, stratify=y_temp2
    )
    
    # Convert to sets for comparison
    set_train_victim = set(X_train_victim)
    set_train_adv = set(X_train_adv)
    set_test_victim = set(X_test_victim)
    set_test_adv = set(X_test_adv)
    
    print("="*60)
    print("DATA SPLIT ANALYSIS")
    print("="*60)
    
    print(f"\nVictim training set: {len(set_train_victim)} samples")
    print(f"Adversarial training set: {len(set_train_adv)} samples")
    print(f"Victim test set: {len(set_test_victim)} samples")
    print(f"Adversarial test set: {len(set_test_adv)} samples")
    
    # Check overlaps
    overlap_train = set_train_victim & set_train_adv
    overlap_test = set_test_victim & set_test_adv
    
    print(f"\n{'='*60}")
    print("OVERLAP DETECTION")
    print("="*60)
    
    print(f"\n1. Training set overlap: {len(overlap_train)} samples")
    print(f"   Percentage: {len(overlap_train)/len(set_train_victim)*100:.2f}%")
    
    if len(overlap_train) == len(set_train_victim):
        print("   ⚠️  WARNING: 100% OVERLAP! Same training data!")
        print("   → This explains the 100% attack success!")
    
    print(f"\n2. Test set overlap: {len(overlap_test)} samples")
    print(f"   Percentage: {len(overlap_test)/len(set_test_victim)*100:.2f}%")
    
    if len(overlap_test) == len(set_test_victim):
        print("   ⚠️  WARNING: 100% OVERLAP! Same test data!")
        print("   → Results are NOT reliable!")
    
    # Check if adversarial train sees test data
    adv_train_sees_test = set_train_adv & set_test_victim
    print(f"\n3. Adversarial training sees victim test: {len(adv_train_sees_test)} samples")
    print(f"   Percentage: {len(adv_train_sees_test)/len(set_test_victim)*100:.2f}%")
    
    if len(adv_train_sees_test) > 0:
        print("   ⚠️  WARNING: DATA LEAKAGE detected!")
        print("   → Adversarial system trained on victim's test data!")
    
    print(f"\n{'='*60}")
    print("DIAGNOSIS")
    print("="*60)
    
    if len(overlap_train) == len(set_train_victim):
        print("\n❌ PROBLEM FOUND: Data Leakage!")
        print("\nThe issue:")
        print("  • Victim and adversarial use SAME data splits")
        print("  • Same random_state=42 → identical splits")
        print("  • Adversarial generator memorizes training data")
        print("  • 100% success is due to memorization, not learning")
        
        print("\nHow to fix:")
        print("  1. Use different random_state for adversarial training")
        print("  2. Or use SEPARATE dataset for adversarial training")
        print("  3. Paper mentions: 'different training sets' explicitly!")
        
        return True  # Leakage detected
    else:
        print("\n✅ No major data leakage detected")
        print("   100% success rate is legitimate!")
        return False

if __name__ == '__main__':
    leakage = check_data_splits()
    
    if leakage:
        print("\n" + "="*60)
        print("RECOMMENDATION")
        print("="*60)
        print("\nTo get realistic results:")
        print("1. Modify load_data() to use different random_state")
        print("2. Or split data manually into victim/adversarial sets")
        print("3. Re-run experiments with proper splits")
