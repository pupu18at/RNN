"""
FIXED VERSION: Generative RNN for creating adversarial examples
Fix: Correct loss function to prevent null-only solutions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_gumbel(shape, eps=1e-20, device='cuda'):
    """Sample from Gumbel(0, 1)"""
    U = torch.rand(shape, device=device)
    return -torch.log(-torch.log(U + eps) + eps)


def gumbel_softmax_sample(logits, temperature=1.0):
    """Draw a sample from the Gumbel-Softmax distribution"""
    y = logits + sample_gumbel(logits.shape, device=logits.device)
    return F.softmax(y / temperature, dim=-1)


def gumbel_softmax(logits, temperature=1.0, hard=False):
    """
    Sample from the Gumbel-Softmax distribution and optionally discretize.
    """
    y = gumbel_softmax_sample(logits, temperature)
    
    if hard:
        y_hard = torch.zeros_like(y)
        y_hard.scatter_(-1, y.argmax(dim=-1, keepdim=True), 1.0)
        y = (y_hard - y).detach() + y
    
    return y


class GenerativeRNN(nn.Module):
    """
    Generative RNN to create adversarial examples by inserting APIs
    Based on sequence-to-sequence model with decoder
    """
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, decoder_length=1, 
                 null_api_index=None):
        super(GenerativeRNN, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.decoder_length = decoder_length
        self.null_api_index = null_api_index if null_api_index is not None else vocab_size - 1
        
        # Encoder
        self.encoder_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        
        # Decoder
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        
        # Projection layers
        self.Ws = nn.Linear(hidden_dim, vocab_size)
        self.Wg = nn.Linear(vocab_size, hidden_dim)
        
    def forward(self, x, lengths=None, temperature=1.0):
        """
        Args:
            x: (batch_size, seq_len) - input malware API sequence
            lengths: (batch_size,) - actual sequence lengths
            temperature: Gumbel-Softmax temperature
            
        Returns:
            adversarial_one_hot: One-hot adversarial sequence (for victim RNN)
            adversarial_gumbel: Gumbel-Softmax adversarial sequence (for substitute RNN)
            null_probs: Probabilities of null API (for regularization)
        """
        batch_size = x.size(0)
        seq_len = x.size(1)
        
        # Encode input sequence
        embedded = self.encoder_embedding(x)
        encoder_out, (h_enc, c_enc) = self.encoder_lstm(embedded)
        
        # Lists to store generated sequences
        adversarial_one_hot = []
        adversarial_gumbel = []
        null_probs_list = []
        
        # For each position in the input sequence
        for t in range(seq_len):
            # Add the original API (one-hot encoded)
            orig_api = F.one_hot(x[:, t], num_classes=self.vocab_size).float()
            adversarial_one_hot.append(orig_api)
            adversarial_gumbel.append(orig_api)
            
            # Generate a small sequence of length L after this API
            h_t = encoder_out[:, t, :].unsqueeze(1)
            
            # Initialize decoder hidden state
            h_dec = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)
            c_dec = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)
            
            generated_one_hot_seq = []
            generated_gumbel_seq = []
            null_probs_seq = []
            
            for tau in range(self.decoder_length):
                if tau == 0:
                    decoder_input = h_t
                else:
                    prev_gumbel = generated_gumbel_seq[-1]
                    decoder_input = self.Wg(prev_gumbel).unsqueeze(1)
                
                # Decoder step
                decoder_out, (h_dec, c_dec) = self.decoder_lstm(decoder_input, (h_dec, c_dec))
                
                # Generate API logits
                logits = self.Ws(decoder_out.squeeze(1))
                probs = F.softmax(logits, dim=-1)
                
                # Sample with Gumbel-Softmax
                gumbel_out = gumbel_softmax(logits, temperature=temperature, hard=False)
                
                # Sample discrete API (one-hot)
                sampled_api = torch.multinomial(probs, 1).squeeze(-1)
                one_hot = F.one_hot(sampled_api, num_classes=self.vocab_size).float()
                
                generated_one_hot_seq.append(one_hot)
                generated_gumbel_seq.append(gumbel_out)
                
                # Track null API probability for regularization
                null_probs_seq.append(probs[:, self.null_api_index])
            
            # Add generated sequences
            adversarial_one_hot.extend(generated_one_hot_seq)
            adversarial_gumbel.extend(generated_gumbel_seq)
            null_probs_list.extend(null_probs_seq)
        
        # Stack into tensors
        adversarial_one_hot = torch.stack(adversarial_one_hot, dim=1)
        adversarial_gumbel = torch.stack(adversarial_gumbel, dim=1)
        
        # Average null probabilities across sequence
        if null_probs_list:
            null_probs = torch.stack(null_probs_list, dim=1).mean(dim=1)
        else:
            null_probs = torch.zeros(batch_size, device=x.device)
        
        return adversarial_one_hot, adversarial_gumbel, null_probs
    
    def generate_adversarial(self, x, temperature=1.0):
        """
        Generate adversarial example and remove null APIs
        Returns discrete API sequence suitable for testing
        """
        with torch.no_grad():
            adv_one_hot, _, _ = self.forward(x, temperature=temperature)
            
            # Convert one-hot to indices
            adv_indices = adv_one_hot.argmax(dim=-1)
            
            # Remove null APIs
            result = []
            for i in range(adv_indices.size(0)):
                seq = adv_indices[i]
                # Filter out null APIs
                filtered_seq = seq[seq != self.null_api_index]
                result.append(filtered_seq)
            
            return result


class AdversarialTrainer:
    """
    FIXED VERSION: Training procedure for the adversarial attack system
    Implements Algorithm 1 from the paper with corrected loss function
    """
    def __init__(self, generative_rnn, substitute_rnn, victim_rnn, 
                 gen_optimizer, sub_optimizer, gamma=0.1, device='cuda'):
        self.generative_rnn = generative_rnn.to(device)
        self.substitute_rnn = substitute_rnn.to(device)
        self.victim_rnn = victim_rnn.to(device)
        self.gen_optimizer = gen_optimizer
        self.sub_optimizer = sub_optimizer
        self.gamma = gamma
        self.device = device
        
        self.criterion = nn.CrossEntropyLoss()
        
    def train_step(self, malware_batch, benign_batch, temperature=1.0):
        """
        Single training step following Algorithm 1
        FIXED: Corrected loss function for generator
        """
        malware_x, malware_lengths = malware_batch
        benign_x, benign_lengths = benign_batch
        
        malware_x = malware_x.to(self.device)
        malware_lengths = malware_lengths.to(self.device)
        benign_x = benign_x.to(self.device)
        benign_lengths = benign_lengths.to(self.device)
        
        # ===== Step 1: Generate adversarial examples from malware =====
        self.generative_rnn.eval()
        with torch.no_grad():
            adv_one_hot, adv_gumbel, null_probs = self.generative_rnn(
                malware_x, malware_lengths, temperature
            )
            # Get victim labels
            adv_discrete = adv_one_hot.argmax(dim=-1)
            victim_output = self.victim_rnn(adv_discrete)
            victim_labels = (torch.sigmoid(victim_output[:, 1]) > 0.5).long()
        
        # ===== Step 2: Train substitute RNN =====
        self.sub_optimizer.zero_grad()
        
        # On benign data
        benign_output = self.substitute_rnn(benign_x, benign_lengths)
        with torch.no_grad():
            victim_benign_output = self.victim_rnn(benign_x, benign_lengths)
            victim_benign_labels = (torch.sigmoid(victim_benign_output[:, 1]) > 0.5).long()
        loss_benign = self.criterion(benign_output, victim_benign_labels)
        
        # On adversarial Gumbel-Softmax sequences
        sub_output = self.substitute_rnn(adv_gumbel)
        loss_adv_sub = self.criterion(sub_output, victim_labels)
        
        loss_substitute = loss_benign + loss_adv_sub
        loss_substitute.backward()
        self.sub_optimizer.step()
        
        # ===== Step 3: Train generative RNN (FIXED) =====
        self.gen_optimizer.zero_grad()
        self.generative_rnn.train()
        
        # Forward pass through generative RNN
        adv_one_hot, adv_gumbel, null_probs = self.generative_rnn(
            malware_x, malware_lengths, temperature
        )
        
        # Get substitute RNN prediction on Gumbel-Softmax output
        sub_output = self.substitute_rnn(adv_gumbel)
        
        # FIXED LOSS FUNCTION:
        # Goal: Minimize malware probability (class 1)
        # Original paper formula: L_G = log(p_S) - γ·E[π_null]
        
        malware_probs = torch.softmax(sub_output, dim=1)[:, 1]  # P(malware)
        benign_probs = torch.softmax(sub_output, dim=1)[:, 0]   # P(benign)
        
        # FIX 1: Use negative log likelihood to minimize malware detection
        # We want to MAXIMIZE benign probability = MINIMIZE malware probability
        attack_loss = malware_probs.mean()  # Minimize this
        
        # FIX 2: Add penalty for high null probability (but with smaller weight)
        # We want some null APIs but not all null
        null_penalty = -self.gamma * null_probs.mean()  # Negative because we want some null
        
        # FIX 3: Add constraint to prevent all-null solutions
        # Penalize when null_prob is too high (> 0.7)
        null_too_high_penalty = torch.relu(null_probs - 0.7).mean() * 10.0
        
        # Total loss
        loss_gen = attack_loss + null_penalty + null_too_high_penalty
        
        loss_gen.backward()
        
        # Gradient clipping to prevent instability
        torch.nn.utils.clip_grad_norm_(self.generative_rnn.parameters(), max_norm=1.0)
        
        self.gen_optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            adv_discrete = adv_one_hot.argmax(dim=-1)
            victim_test_output = self.victim_rnn(adv_discrete)
            victim_test_probs = torch.sigmoid(victim_test_output[:, 1])
            detection_rate = (victim_test_probs > 0.5).float().mean()
        
        return {
            'loss_substitute': loss_substitute.item(),
            'loss_generative': loss_gen.item(),
            'detection_rate': detection_rate.item(),
            'null_prob': null_probs.mean().item(),
            'attack_loss': attack_loss.item(),
            'null_penalty': null_penalty.item()
        }