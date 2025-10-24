"""
Analyze adversarial sequence lengths to check if they're unrealistic
"""

import torch
import pandas as pd
from adversarial_generator import GenerativeRNN
from malware_detection_models import get_model
from data_loader import load_data, get_dataloaders
import numpy as np

def analyze_adversarial_sequences(model_path='results/adversarial_models/adversarial_LSTM.pth',
                                  csv_path='api_test.csv'):
    """Analyze the characteristics of generated adversarial sequences"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load adversarial model
    checkpoint = torch.load(model_path, map_location=device)
    
    # Load data
    data_dict = load_data(csv_path, train_ratio=0.3, val_ratio=0.1, test_ratio=0.2)
    dataloaders = get_dataloaders(data_dict, batch_size=32)
    
    # Recreate generative RNN
    generative_rnn = GenerativeRNN(
        vocab_size=data_dict['vocab_size'],
        embedding_dim=128,
        hidden_dim=128,
        decoder_length=1,
        null_api_index=data_dict['null_api_index']
    ).to(device)
    generative_rnn.load_state_dict(checkpoint['generative_rnn'])
    generative_rnn.eval()
    
    print("="*60)
    print("ADVERSARIAL SEQUENCE ANALYSIS")
    print("="*60)
    
    original_lengths = []
    adversarial_lengths = []
    num_inserted_apis = []
    null_counts = []
    
    with torch.no_grad():
        for sequences, lengths, labels in dataloaders['test_loader']:
            sequences = sequences.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            
            # Only analyze malware
            malware_mask = labels == 1
            if not malware_mask.any():
                continue
            
            malware_seq = sequences[malware_mask]
            malware_lengths = lengths[malware_mask]
            
            # Generate adversarial
            adv_one_hot, _, _ = generative_rnn(malware_seq, malware_lengths, temperature=10.0)
            adv_discrete = adv_one_hot.argmax(dim=-1)
            
            # Analyze each sequence
            for i in range(malware_seq.size(0)):
                orig_len = malware_lengths[i].item()
                adv_seq = adv_discrete[i]
                
                # Remove padding
                adv_seq_clean = adv_seq[adv_seq != 0]
                
                # Count nulls
                null_count = (adv_seq_clean == data_dict['null_api_index']).sum().item()
                
                # Remove nulls to get actual length
                adv_seq_no_null = adv_seq_clean[adv_seq_clean != data_dict['null_api_index']]
                adv_len = len(adv_seq_no_null)
                
                original_lengths.append(orig_len)
                adversarial_lengths.append(adv_len)
                num_inserted_apis.append(adv_len - orig_len)
                null_counts.append(null_count)
    
    # Statistics
    original_lengths = np.array(original_lengths)
    adversarial_lengths = np.array(adversarial_lengths)
    num_inserted = np.array(num_inserted_apis)
    null_counts = np.array(null_counts)
    
    print(f"\n{'='*60}")
    print("LENGTH STATISTICS")
    print("="*60)
    
    print(f"\nOriginal sequences:")
    print(f"  Mean length: {original_lengths.mean():.2f}")
    print(f"  Std: {original_lengths.std():.2f}")
    print(f"  Min/Max: {original_lengths.min()}/{original_lengths.max()}")
    
    print(f"\nAdversarial sequences:")
    print(f"  Mean length: {adversarial_lengths.mean():.2f}")
    print(f"  Std: {adversarial_lengths.std():.2f}")
    print(f"  Min/Max: {adversarial_lengths.min()}/{adversarial_lengths.max()}")
    
    print(f"\nInserted APIs per sequence:")
    print(f"  Mean: {num_inserted.mean():.2f}")
    print(f"  Std: {num_inserted.std():.2f}")
    print(f"  Min/Max: {num_inserted.min()}/{num_inserted.max()}")
    
    print(f"\nNull APIs per sequence:")
    print(f"  Mean: {null_counts.mean():.2f}")
    print(f"  Percentage of inserted: {null_counts.sum()/num_inserted.sum()*100:.2f}%")
    
    # Length increase ratio
    length_ratio = adversarial_lengths / original_lengths
    print(f"\nLength increase ratio:")
    print(f"  Mean: {length_ratio.mean():.2f}x")
    print(f"  Median: {np.median(length_ratio):.2f}x")
    
    print(f"\n{'='*60}")
    print("DIAGNOSIS")
    print("="*60)
    
    if length_ratio.mean() > 2.0:
        print("\n⚠️  WARNING: Sequences are 2x longer on average!")
        print("   → This is VERY suspicious and unrealistic")
        print("   → Real malware rarely doubles in API calls")
        
    if null_counts.mean() < 0.1:
        print("\n⚠️  WARNING: Almost no null APIs!")
        print(f"   null_prob ≈ {null_counts.sum()/num_inserted.sum():.4f}")
        print("   → Generator inserts after EVERY API")
        print("   → This is why attack is so successful")
        print("   → But sequences become unnatural")
        
    if num_inserted.mean() > original_lengths.mean():
        print("\n⚠️  WARNING: More APIs inserted than original!")
        print("   → Adversarial sequences are very different")
        print("   → May not be realistic in practice")
    
    # Show examples
    print(f"\n{'='*60}")
    print("SAMPLE SEQUENCES (first 3)")
    print("="*60)
    
    for i in range(min(3, len(original_lengths))):
        print(f"\nExample {i+1}:")
        print(f"  Original length: {original_lengths[i]}")
        print(f"  Adversarial length: {adversarial_lengths[i]}")
        print(f"  Inserted: {num_inserted[i]} APIs ({num_inserted[i]/original_lengths[i]*100:.1f}% increase)")
        print(f"  Null count: {null_counts[i]}")
    
    return {
        'original_lengths': original_lengths,
        'adversarial_lengths': adversarial_lengths,
        'num_inserted': num_inserted,
        'null_counts': null_counts
    }

if __name__ == '__main__':
    try:
        results = analyze_adversarial_sequences()
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure you have:")
        print("  1. Trained adversarial models in results/adversarial_models/")
        print("  2. api_test.csv in current directory")
