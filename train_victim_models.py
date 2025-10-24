"""
Training script for victim RNN models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import json
import os

from malware_detection_models import get_model
from data_loader import load_data, get_dataloaders


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for sequences, lengths, labels in tqdm(dataloader, desc="Training", leave=False):
        sequences = sequences.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(sequences, lengths)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Collect predictions
        probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
        all_preds.extend(probs)
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss, all_preds, all_labels


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for sequences, lengths, labels in tqdm(dataloader, desc="Evaluating", leave=False):
            sequences = sequences.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(sequences, lengths)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            # Collect predictions
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss, all_preds, all_labels


def calculate_metrics(preds, labels, threshold=0.5):
    """Calculate classification metrics"""
    preds_binary = (np.array(preds) >= threshold).astype(int)
    labels = np.array(labels)
    
    # Calculate AUC (can handle probabilistic predictions)
    auc = roc_auc_score(labels, preds)
    
    # Calculate other metrics
    acc = accuracy_score(labels, preds_binary)
    
    # For precision and recall, handle case where there are no predicted positives
    if preds_binary.sum() > 0:
        precision = precision_score(labels, preds_binary, zero_division=0)
    else:
        precision = 0.0
    
    recall = recall_score(labels, preds_binary, zero_division=0)
    
    # Calculate detection rate (for malware class)
    malware_mask = labels == 1
    if malware_mask.sum() > 0:
        detection_rate = (preds_binary[malware_mask] == 1).mean()
    else:
        detection_rate = 0.0
    
    return {
        'auc': auc,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'detection_rate': detection_rate
    }


def train_victim_model(model_name, data_dict, config, save_dir='models'):
    """
    Train a victim RNN model
    
    Args:
        model_name: Name of the model (e.g., 'LSTM', 'BiLSTM-Attention')
        data_dict: Data dictionary from load_data()
        config: Configuration dictionary
        save_dir: Directory to save models
        
    Returns:
        Trained model and training history
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nTraining {model_name} on {device}")
    
    # Create model
    model = get_model(
        model_name,
        vocab_size=data_dict['vocab_size'],
        embedding_dim=config.get('embedding_dim', 128),
        hidden_dim=config.get('hidden_dim', 128),
        num_layers=config.get('num_layers', 1)
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create dataloaders
    dataloaders = get_dataloaders(
        data_dict,
        batch_size=config.get('batch_size', 32),
        num_workers=0
    )
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.get('learning_rate', 0.001))
    
    # Training loop
    num_epochs = config.get('num_epochs', 50)
    best_val_auc = 0
    best_model_state = None
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_auc': [],
        'val_auc': [],
        'train_accuracy': [],
        'val_accuracy': []
    }
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss, train_preds, train_labels = train_epoch(
            model, dataloaders['train_loader'], criterion, optimizer, device
        )
        train_metrics = calculate_metrics(train_preds, train_labels)
        
        # Validate
        val_loss, val_preds, val_labels = evaluate(
            model, dataloaders['val_loader'], criterion, device
        )
        val_metrics = calculate_metrics(val_preds, val_labels)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_auc'].append(train_metrics['auc'])
        history['val_auc'].append(val_metrics['auc'])
        history['train_accuracy'].append(train_metrics['accuracy'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        
        print(f"Train Loss: {train_loss:.4f} | Train AUC: {train_metrics['auc']:.4f} | "
              f"Train Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val AUC: {val_metrics['auc']:.4f} | "
              f"Val Acc: {val_metrics['accuracy']:.4f}")
        
        # Save best model
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            best_model_state = model.state_dict().copy()
            print(f"New best model! Val AUC: {best_val_auc:.4f}")
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Evaluate on test set
    test_loss, test_preds, test_labels = evaluate(
        model, dataloaders['test_loader'], criterion, device
    )
    test_metrics = calculate_metrics(test_preds, test_labels)
    
    print(f"\nTest Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test AUC: {test_metrics['auc']:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    print(f"Test Detection Rate: {test_metrics['detection_rate']:.4f}")
    
    # Save model
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f'{model_name.replace(" ", "_")}.pth')
    torch.save({
        'model_state_dict': best_model_state,
        'model_name': model_name,
        'config': config,
        'vocab_size': data_dict['vocab_size'],
        'test_metrics': test_metrics,
        'history': history
    }, model_path)
    print(f"Model saved to {model_path}")
    
    return model, history, test_metrics


def train_all_victim_models(csv_path, save_dir='models'):
    """Train all victim models from the paper"""
    
    # Load data
    print("Loading data...")
    data_dict = load_data(csv_path, train_ratio=0.3, val_ratio=0.1, test_ratio=0.2)
    
    # Training configuration
    config = {
        'embedding_dim': 128,
        'hidden_dim': 128,
        'num_layers': 1,
        'batch_size': 32,
        'learning_rate': 0.001,
        'num_epochs': 30
    }
    
    # Models to train (as in Table 1 of the paper)
    model_names = [
        'LSTM',
        'BiLSTM',
        'LSTM-Average',
        'BiLSTM-Average',
        'LSTM-Attention',
        'BiLSTM-Attention'
    ]
    
    results = {}
    
    for model_name in model_names:
        print("\n" + "="*60)
        print(f"Training {model_name}")
        print("="*60)
        
        model, history, test_metrics = train_victim_model(
            model_name, data_dict, config, save_dir
        )
        
        results[model_name] = {
            'test_metrics': test_metrics,
            'best_val_auc': max(history['val_auc'])
        }
    
    # Save summary
    summary_path = os.path.join(save_dir, 'victim_models_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"{'Model':<20} {'Train AUC':<12} {'Test AUC':<12} {'Detection Rate':<15}")
    print("-"*60)
    
    for model_name, res in results.items():
        print(f"{model_name:<20} {res['best_val_auc']:<12.2%} "
              f"{res['test_metrics']['auc']:<12.2%} "
              f"{res['test_metrics']['detection_rate']:<15.2%}")
    
    return results


if __name__ == '__main__':
    # Train all victim models
    csv_path = 'api_test.csv'
    save_dir = 'victim_models'
    
    results = train_all_victim_models(csv_path, save_dir)
