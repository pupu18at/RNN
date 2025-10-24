"""
COMPATIBLE VERSION: Works with both old and fixed adversarial_generator.py
Main script to run the complete experiment
"""

import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import json
import os
import argparse

from malware_detection_models import get_model
from adversarial_generator import GenerativeRNN, AdversarialTrainer
from data_loader import load_data, get_dataloaders
from train_victim_models import calculate_metrics


def test_adversarial_attack(generative_rnn, victim_rnn, test_loader, device, temperature=1.0):
    """Test the adversarial attack on test set"""
    generative_rnn.eval()
    victim_rnn.eval()
    
    original_preds = []
    original_labels = []
    adv_preds = []
    
    with torch.no_grad():
        for sequences, lengths, labels in tqdm(test_loader, desc="Testing attack"):
            sequences = sequences.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            
            # Only test on malware
            malware_mask = labels == 1
            if not malware_mask.any():
                continue
            
            malware_seq = sequences[malware_mask]
            malware_lengths = lengths[malware_mask]
            malware_labels = labels[malware_mask]
            
            # Get original predictions
            orig_output = victim_rnn(malware_seq, malware_lengths)
            orig_probs = torch.softmax(orig_output, dim=1)[:, 1]
            
            # Generate adversarial examples
            adv_one_hot, _, _ = generative_rnn(malware_seq, malware_lengths, temperature)
            adv_discrete = adv_one_hot.argmax(dim=-1)
            
            # Get adversarial predictions
            adv_output = victim_rnn(adv_discrete)
            adv_probs = torch.softmax(adv_output, dim=1)[:, 1]
            
            # Collect results
            original_preds.extend(orig_probs.cpu().numpy())
            adv_preds.extend(adv_probs.cpu().numpy())
            original_labels.extend(malware_labels.cpu().numpy())
    
    # Calculate detection rates
    original_detected = (np.array(original_preds) > 0.5).mean()
    adv_detected = (np.array(adv_preds) > 0.5).mean()
    
    return {
        'original_detection_rate': original_detected,
        'adversarial_detection_rate': adv_detected,
        'attack_success_rate': 1 - adv_detected
    }


def train_adversarial_system(victim_model_path, data_dict, config, save_dir='adversarial_models'):
    """Train the adversarial attack system for a specific victim model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load victim model
    print(f"\nLoading victim model from {victim_model_path}")
    checkpoint = torch.load(victim_model_path, map_location=device)
    victim_model = get_model(
        checkpoint['model_name'],
        vocab_size=checkpoint['vocab_size'],
        embedding_dim=checkpoint['config'].get('embedding_dim', 128),
        hidden_dim=checkpoint['config'].get('hidden_dim', 128),
        num_layers=checkpoint['config'].get('num_layers', 1)
    ).to(device)
    victim_model.load_state_dict(checkpoint['model_state_dict'])
    victim_model.eval()
    for param in victim_model.parameters():
        param.requires_grad = False
    
    print(f"Victim model: {checkpoint['model_name']}")
    print(f"Test AUC: {checkpoint['test_metrics']['auc']:.4f}")
    print(f"Test Detection Rate: {checkpoint['test_metrics']['detection_rate']:.4f}")
    
    # Create adversarial models
    vocab_size = data_dict['vocab_size']
    null_api_index = data_dict['null_api_index']
    
    generative_rnn = GenerativeRNN(
        vocab_size=vocab_size,
        embedding_dim=config.get('embedding_dim', 128),
        hidden_dim=config.get('hidden_dim', 128),
        decoder_length=config.get('decoder_length', 1),
        null_api_index=null_api_index
    ).to(device)
    
    substitute_rnn = get_model(
        'BiLSTM-Attention',
        vocab_size=vocab_size,
        embedding_dim=config.get('embedding_dim', 128),
        hidden_dim=config.get('hidden_dim', 128),
        num_layers=1
    ).to(device)
    
    print(f"\nGenerative RNN parameters: {sum(p.numel() for p in generative_rnn.parameters()):,}")
    print(f"Substitute RNN parameters: {sum(p.numel() for p in substitute_rnn.parameters()):,}")
    
    # Create optimizers
    gen_optimizer = optim.Adam(generative_rnn.parameters(), lr=config.get('gen_lr', 0.001))
    sub_optimizer = optim.Adam(substitute_rnn.parameters(), lr=config.get('sub_lr', 0.001))
    
    # Create trainer
    trainer = AdversarialTrainer(
        generative_rnn=generative_rnn,
        substitute_rnn=substitute_rnn,
        victim_rnn=victim_model,
        gen_optimizer=gen_optimizer,
        sub_optimizer=sub_optimizer,
        gamma=config.get('gamma', 0.1),
        device=device
    )
    
    # Create dataloaders
    dataloaders = get_dataloaders(
        data_dict,
        batch_size=config.get('batch_size', 32),
        num_workers=0
    )
    
    # Training loop
    num_epochs = config.get('num_epochs', 20)
    temperature = config.get('temperature', 10.0)
    
    history = {
        'loss_substitute': [],
        'loss_generative': [],
        'detection_rate': [],
        'null_prob': []
    }
    
    print(f"\nTraining for {num_epochs} epochs...")
    print(f"Temperature: {temperature}")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        epoch_metrics = {
            'loss_substitute': [],
            'loss_generative': [],
            'detection_rate': [],
            'null_prob': []
        }
        
        # Training
        progress_bar = tqdm(dataloaders['train_loader'], desc="Training")
        for sequences, lengths, labels in progress_bar:
            # Split into malware and benign
            malware_mask = labels == 1
            benign_mask = labels == 0
            
            if not malware_mask.any() or not benign_mask.any():
                continue
            
            malware_batch = (sequences[malware_mask], lengths[malware_mask])
            benign_batch = (sequences[benign_mask], lengths[benign_mask])
            
            # Training step
            metrics = trainer.train_step(malware_batch, benign_batch, temperature)
            
            # COMPATIBLE: Only use keys that exist in metrics
            for key in epoch_metrics.keys():
                if key in metrics:
                    epoch_metrics[key].append(metrics[key])
            
            # Update progress bar
            progress_bar.set_postfix({
                'det_rate': f"{metrics['detection_rate']:.3f}",
                'null_prob': f"{metrics['null_prob']:.3f}"
            })
        
        # Average epoch metrics
        for key in epoch_metrics:
            if epoch_metrics[key]:  # Only if list is not empty
                avg_value = np.mean(epoch_metrics[key])
                history[key].append(avg_value)
                print(f"{key}: {avg_value:.4f}")
    
    # Test on test set
    print("\n" + "="*60)
    print("Testing on test set")
    print("="*60)
    
    test_results = test_adversarial_attack(
        generative_rnn, victim_model, dataloaders['test_loader'], device, temperature
    )
    
    print(f"Original Detection Rate: {test_results['original_detection_rate']:.2%}")
    print(f"Adversarial Detection Rate: {test_results['adversarial_detection_rate']:.2%}")
    print(f"Attack Success Rate: {test_results['attack_success_rate']:.2%}")
    
    # Save models
    os.makedirs(save_dir, exist_ok=True)
    victim_name = checkpoint['model_name'].replace(' ', '_')
    
    save_path = os.path.join(save_dir, f'adversarial_{victim_name}.pth')
    torch.save({
        'generative_rnn': generative_rnn.state_dict(),
        'substitute_rnn': substitute_rnn.state_dict(),
        'victim_model_name': checkpoint['model_name'],
        'config': config,
        'test_results': test_results,
        'history': history
    }, save_path)
    print(f"\nModels saved to {save_path}")
    
    return test_results, history


def run_full_experiment(csv_path, victim_models_dir='victim_models', results_dir='results'):
    """Run the complete experiment"""
    print("="*80)
    print("RUNNING COMPLETE EXPERIMENT")
    print("="*80)
    
    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    data_dict = load_data(csv_path, train_ratio=0.3, val_ratio=0.1, test_ratio=0.2)
    
    # Step 2: Train victim models (if not already trained)
    print("\n[Step 2] Training victim models...")
    from train_victim_models import train_all_victim_models
    
    if not os.path.exists(victim_models_dir):
        victim_results = train_all_victim_models(csv_path, victim_models_dir)
    else:
        print(f"Victim models already exist in {victim_models_dir}")
        # Load existing results
        summary_path = os.path.join(victim_models_dir, 'victim_models_summary.json')
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                victim_results = json.load(f)
        else:
            victim_results = {}
    
    # Step 3: Train adversarial systems for each victim
    print("\n[Step 3] Training adversarial attack systems...")
    
    # FIXED CONFIG with much smaller gamma
    adversarial_config = {
        'embedding_dim': 128,
        'hidden_dim': 128,
        'decoder_length': 1,
        'batch_size': 32,
        'gen_lr': 0.001,
        'sub_lr': 0.001,
        'gamma': 0.0001,        # FIXED: Reduced from 0.01 to 0.0001
        'temperature': 10.0,
        'num_epochs': 20        # Increased from 15 to 20
    }
    
    model_names = [
        'LSTM',
        'BiLSTM',
        'LSTM-Average',
        'BiLSTM-Average',
        'LSTM-Attention',
        'BiLSTM-Attention'
    ]
    
    attack_results = {}
    
    for model_name in model_names:
        print("\n" + "="*80)
        print(f"Attacking {model_name}")
        print("="*80)
        
        victim_path = os.path.join(victim_models_dir, f'{model_name.replace(" ", "_")}.pth')
        
        if not os.path.exists(victim_path):
            print(f"Victim model not found: {victim_path}")
            continue
        
        test_results, history = train_adversarial_system(
            victim_path, data_dict, adversarial_config, 
            save_dir=os.path.join(results_dir, 'adversarial_models')
        )
        
        attack_results[model_name] = test_results
    
    # Step 4: Compile and display results
    print("\n" + "="*80)
    print("FINAL RESULTS (Table 2 Recreation)")
    print("="*80)
    print(f"{'Model':<20} {'Original Det.':<15} {'Adversarial Det.':<18} {'Attack Success':<15}")
    print("-"*80)
    
    for model_name in model_names:
        if model_name in attack_results:
            res = attack_results[model_name]
            print(f"{model_name:<20} "
                  f"{res['original_detection_rate']:<15.2%} "
                  f"{res['adversarial_detection_rate']:<18.2%} "
                  f"{res['attack_success_rate']:<15.2%}")
    
    # Save final results
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, 'experiment_results.json')
    
    final_results = {
        'victim_models': victim_results,
        'adversarial_attacks': attack_results,
        'config': adversarial_config
    }
    
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    
    return final_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run adversarial malware detection experiments')
    parser.add_argument('--csv_path', type=str, default='api_test.csv',
                       help='Path to the CSV file')
    parser.add_argument('--victim_dir', type=str, default='victim_models',
                       help='Directory for victim models')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory for results')
    
    args = parser.parse_args()
    
    # Run the complete experiment
    results = run_full_experiment(
        csv_path=args.csv_path,
        victim_models_dir=args.victim_dir,
        results_dir=args.results_dir
    )
