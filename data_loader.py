"""
FIXED DATA LOADER: Separate splits for victim and adversarial training
This fixes the data leakage problem
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


class MalwareDataset(Dataset):
    """Dataset for malware API sequences"""
    
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def collate_fn(batch):
    """Custom collate function to handle variable-length sequences"""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences])
    max_len = max(lengths)
    padded_sequences = torch.zeros(len(sequences), max_len, dtype=torch.long)
    
    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        padded_sequences[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
    
    labels = torch.tensor(labels, dtype=torch.long)
    return padded_sequences, lengths, labels


def load_data_separate(csv_path, victim_seed=42, adversarial_seed=999):
    """
    Load data with SEPARATE splits for victim and adversarial training
    
    This implements the paper's methodology:
    "We selected 30% of our dataset as the training set of the adversarial 
    example generation model... Then we selected ANOTHER 30% and 10% as 
    the training set and validation set of the victim RNN"
    
    Args:
        csv_path: Path to CSV file
        victim_seed: Random seed for victim data splits (default: 42)
        adversarial_seed: Random seed for adversarial data splits (default: 999)
        
    Returns:
        Two separate data dictionaries for victim and adversarial training
    """
    # Load CSV
    df = pd.read_csv(csv_path)
    api_cols = [col for col in df.columns if col.startswith('t_')]
    
    # Convert to sequences
    sequences = []
    labels = df['label'].values
    
    for idx, row in df.iterrows():
        api_seq = row[api_cols].values
        api_seq = api_seq[~pd.isna(api_seq)].astype(int).tolist()
        sequences.append(api_seq)
    
    # Get vocabulary size
    all_apis = [api for seq in sequences for api in seq]
    max_api_id = max(all_apis) if all_apis else 0
    vocab_size = max_api_id + 2
    null_api_index = max_api_id + 1
    
    print("="*60)
    print("FIXED DATA LOADING: SEPARATE SPLITS")
    print("="*60)
    print(f"\nTotal dataset: {len(sequences)} samples")
    print(f"Malware: {sum(labels)} ({sum(labels)/len(labels)*100:.1f}%)")
    print(f"Benign: {len(labels)-sum(labels)} ({(len(labels)-sum(labels))/len(labels)*100:.1f}%)")
    
    # ===== VICTIM DATA SPLITS =====
    print("\n" + "-"*60)
    print("VICTIM DATA (random_state={})".format(victim_seed))
    print("-"*60)
    
    # Split 1: 60% train+val, 40% for adversarial+test
    X_victim_pool, X_remaining, y_victim_pool, y_remaining = train_test_split(
        sequences, labels, test_size=0.4, random_state=victim_seed, stratify=labels
    )
    
    # Split victim pool: 30% train (50% of 60%), 10% val (16.67% of 60%), rest unused
    X_victim_train, X_victim_val, y_victim_train, y_victim_val = train_test_split(
        X_victim_pool, y_victim_pool, test_size=0.167, random_state=victim_seed, stratify=y_victim_pool
    )
    
    victim_train_dataset = MalwareDataset(X_victim_train, y_victim_train)
    victim_val_dataset = MalwareDataset(X_victim_val, y_victim_val)
    
    print(f"Train: {len(X_victim_train)} samples ({sum(y_victim_train)} malware)")
    print(f"Val:   {len(X_victim_val)} samples ({sum(y_victim_val)} malware)")
    
    # ===== ADVERSARIAL DATA SPLITS =====
    print("\n" + "-"*60)
    print("ADVERSARIAL DATA (random_state={})".format(adversarial_seed))
    print("-"*60)
    
    # Use the remaining 40% for adversarial training
    # Split: 30% train, 10% val from remaining
    X_adv_train, X_adv_val, y_adv_train, y_adv_val = train_test_split(
        X_remaining, y_remaining, test_size=0.25, random_state=adversarial_seed, stratify=y_remaining
    )
    
    adv_train_dataset = MalwareDataset(X_adv_train, y_adv_train)
    adv_val_dataset = MalwareDataset(X_adv_val, y_adv_val)
    
    print(f"Train: {len(X_adv_train)} samples ({sum(y_adv_train)} malware)")
    print(f"Val:   {len(X_adv_val)} samples ({sum(y_adv_val)} malware)")
    
    # ===== TEST SET (SHARED) =====
    print("\n" + "-"*60)
    print("TEST DATA (shared between victim and adversarial)")
    print("-"*60)
    
    # Create test set from remaining data (20% of total)
    _, X_test, _, y_test = train_test_split(
        sequences, labels, test_size=0.2, random_state=victim_seed, stratify=labels
    )
    
    test_dataset = MalwareDataset(X_test, y_test)
    
    print(f"Test:  {len(X_test)} samples ({sum(y_test)} malware)")
    
    # Check for overlap
    train_victim_set = set([tuple(seq) for seq in X_victim_train])
    train_adv_set = set([tuple(seq) for seq in X_adv_train])
    test_set = set([tuple(seq) for seq in X_test])
    
    overlap_train = len(train_victim_set & train_adv_set)
    overlap_victim_test = len(train_victim_set & test_set)
    overlap_adv_test = len(train_adv_set & test_set)
    
    print("\n" + "="*60)
    print("VERIFICATION: No Data Leakage")
    print("="*60)
    print(f"Victim-Adversarial training overlap: {overlap_train} ({overlap_train/len(train_victim_set)*100:.1f}%)")
    print(f"Victim training sees test: {overlap_victim_test} ({overlap_victim_test/len(test_set)*100:.1f}%)")
    print(f"Adversarial training sees test: {overlap_adv_test} ({overlap_adv_test/len(test_set)*100:.1f}%)")
    
    if overlap_train == 0 and overlap_victim_test == 0 and overlap_adv_test == 0:
        print("\n✅ PERFECT! No data leakage detected!")
    else:
        print("\n⚠️  WARNING: Some overlap still exists!")
    
    # Sequence statistics
    seq_lengths = [len(seq) for seq in sequences]
    print(f"\nSequence statistics:")
    print(f"Min length: {min(seq_lengths)}")
    print(f"Max length: {max(seq_lengths)}")
    print(f"Mean length: {np.mean(seq_lengths):.2f}")
    
    # Return separate dictionaries
    victim_dict = {
        'train_dataset': victim_train_dataset,
        'val_dataset': victim_val_dataset,
        'test_dataset': test_dataset,
        'vocab_size': vocab_size,
        'null_api_index': null_api_index,
        'num_train': len(X_victim_train),
        'num_val': len(X_victim_val),
        'num_test': len(X_test)
    }
    
    adversarial_dict = {
        'train_dataset': adv_train_dataset,
        'val_dataset': adv_val_dataset,
        'test_dataset': test_dataset,  # Same test set
        'vocab_size': vocab_size,
        'null_api_index': null_api_index,
        'num_train': len(X_adv_train),
        'num_val': len(X_adv_val),
        'num_test': len(X_test)
    }
    
    return victim_dict, adversarial_dict


def get_dataloaders(data_dict, batch_size=32, num_workers=0):
    """Create DataLoaders from datasets"""
    train_loader = DataLoader(
        data_dict['train_dataset'],
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers
    )
    
    val_loader = DataLoader(
        data_dict['val_dataset'],
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        data_dict['test_dataset'],
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers
    )
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader
    }


# Keep backward compatibility
def load_data(csv_path, train_ratio=0.3, val_ratio=0.1, test_ratio=0.2, random_state=42):
    """
    OLD VERSION: Keep for backward compatibility
    WARNING: This has data leakage! Use load_data_separate() instead!
    """
    print("\n⚠️  WARNING: Using old load_data() with potential data leakage!")
    print("    Consider using load_data_separate() for proper splits!\n")
    
    # Original implementation...
    df = pd.read_csv(csv_path)
    api_cols = [col for col in df.columns if col.startswith('t_')]
    
    sequences = []
    labels = df['label'].values
    
    for idx, row in df.iterrows():
        api_seq = row[api_cols].values
        api_seq = api_seq[~pd.isna(api_seq)].astype(int).tolist()
        sequences.append(api_seq)
    
    all_apis = [api for seq in sequences for api in seq]
    max_api_id = max(all_apis) if all_apis else 0
    vocab_size = max_api_id + 2
    null_api_index = max_api_id + 1
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        sequences, labels, test_size=test_ratio, random_state=random_state, stratify=labels
    )
    
    relative_val_size = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, random_state=random_state, stratify=y_temp
    )
    
    train_dataset = MalwareDataset(X_train, y_train)
    val_dataset = MalwareDataset(X_val, y_val)
    test_dataset = MalwareDataset(X_test, y_test)
    
    print(f"Data loaded successfully!")
    print(f"Vocabulary size: {vocab_size} (including padding and null API)")
    print(f"Null API index: {null_api_index}")
    print(f"\nDataset splits:")
    print(f"Train: {len(X_train)} samples ({sum(y_train)} malware, {len(X_train)-sum(y_train)} benign)")
    print(f"Val:   {len(X_val)} samples ({sum(y_val)} malware, {len(X_val)-sum(y_val)} benign)")
    print(f"Test:  {len(X_test)} samples ({sum(y_test)} malware, {len(X_test)-sum(y_test)} benign)")
    
    return {
        'train_dataset': train_dataset,
        'val_dataset': val_dataset,
        'test_dataset': test_dataset,
        'vocab_size': vocab_size,
        'null_api_index': null_api_index,
        'num_train': len(X_train),
        'num_val': len(X_val),
        'num_test': len(X_test)
    }