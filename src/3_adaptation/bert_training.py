import os
import subprocess

if "CUDA_VISIBLE_DEVICES" in os.environ:
    print(f"[INFO] Using pre-set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
else:
    try:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,index", "--format=csv,noheader,nounits"]
        ).decode("utf-8").strip().split("\n")
        gpu_id = max([line.split(",") for line in gpu_info], key=lambda x: int(x[0]))[1]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"[INFO] Using GPU {gpu_id} with most free memory")
    except Exception as e:
        print(f"[WARN] Could not auto-select GPU, defaulting to CUDA. Error: {e}")


def run_with_model_custom_epoch_orders(pretrained_model_path, epoch_data_list, test_data, batch_size=32, max_len=512, lr=2e-5, disable_bar=False):
    """
    Trains the model using a custom order of training samples for each epoch.
    epoch_data_list: list of DataFrames, each DataFrame contains the data for that epoch in the desired order.
    """
    epochs = len(epoch_data_list)
    test_texts, test_labels = test_data['data'].tolist(), test_data['label'].tolist()
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    if pretrained_model_path is not None:
        model.load_state_dict(torch.load(pretrained_model_path, map_location='cpu'))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    test_dataset = TextDataset(test_texts, test_labels, tokenizer, max_len)
    all_batch_aucs = []
    for epoch, epoch_df in enumerate(epoch_data_list):
        train_texts = epoch_df['data'].tolist()
        train_labels = epoch_df['label'].tolist()
        train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        class_weights = torch.tensor(
            compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels),
            dtype=torch.float
        ).to(device)
        optimizer = AdamW(model.parameters(), lr=lr)
        num_training_steps = len(train_dataloader)
        lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)
        print(f"\n🚀 Epoch {epoch + 1}/{epochs} (custom order)")
        train_loss, train_accuracy, batch_losses_train, batch_aucs_train = train_model(
            model, train_dataloader, optimizer, lr_scheduler, device, class_weights,
            test_dataset, batch_size, disable_bar
        )
        print(f"📉 Train Loss: {train_loss:.4f} | ✅ Train Accuracy: {train_accuracy:.4f}")
        all_batch_aucs.extend(batch_aucs_train)
    return all_batch_aucs
def get_training_sample_orders(train_data, epochs=3, batch_size=32, max_len=512, disable_bar=False):
    """
    Returns a list of lists, where each inner list contains the order of sample indices used in each epoch.
    If your DataLoader uses shuffle=True, the order will be different each epoch.
    """
    train_texts = train_data['data'].tolist()
    train_labels = train_data['label'].tolist()
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
    sample_orders = []
    for epoch in range(epochs):
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)  # Change to True if you want shuffled order
        epoch_order = []
        for batch_indices, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1} Sample Order", leave=False, disable=disable_bar)):
            # Calculate the indices for this batch
            start_idx = batch_indices * batch_size
            end_idx = min(start_idx + batch_size, len(dataset))
            batch_order = list(range(start_idx, end_idx))
            epoch_order.extend(batch_order)
        sample_orders.append(epoch_order)
    return sample_orders
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification, get_scheduler
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
from tqdm import tqdm

# 1. Load Dataset
def load_dataset(csv_path, hard_label=False):
    df = pd.read_csv(csv_path)
    if hard_label:
        df = df[(df['hate_group_prec'] == 1) | (df['hate_group_prec'] == 0)]
    return df

# 2. Create Dataset Class
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = self.texts[index]
        label = self.labels[index]

        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            'text': text,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }

# 3. AUC Calculation on Entire Test Set
def calculate_auc(model, test_dataset, device, batch_size):
    model.eval()
    dataloader = DataLoader(test_dataset, batch_size=batch_size)
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].cpu().numpy()
            outputs = model(input_ids, attention_mask=attention_mask)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1).cpu().numpy()
            all_labels.extend(labels)
            all_probs.extend(probs[:, 1])  # Assuming class 1 is the positive class

    return roc_auc_score(all_labels, all_probs)

def save_aucs_to_csv(all_aucs, filename="aucs_per_batch_09052025.csv"):
    max_len = max(len(epoch_auc) for epoch_auc in all_aucs)
    df = pd.DataFrame([
        aucs + [None] * (max_len - len(aucs)) for aucs in all_aucs
    ])
    df.columns = [f"Batch_{i+1}" for i in range(max_len)]
    df.index.name = "Epoch"
    df.to_csv(filename)


# 4. Modified Training Loop (AUC per batch)
def train_model(model, dataloader, optimizer, lr_scheduler, device, class_weights, test_dataset, batch_size, disable_bar=False):
    model.train()
    total_loss = 0
    correct_predictions = 0
    total_samples = 0
    batch_losses = []
    batch_aucs = []

    for batch in tqdm(dataloader, desc="Training", leave=False, disable=disable_bar):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = torch.nn.CrossEntropyLoss(weight=class_weights)(outputs.logits, labels)
        batch_losses.append(loss.item())
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

        predictions = torch.argmax(outputs.logits, dim=1)
        correct_predictions += (predictions == labels).sum().item()
        total_samples += labels.size(0)

        # AUC on entire test set
        auc = calculate_auc(model, test_dataset, device, batch_size)
        batch_aucs.append(auc)
        model.train()

    accuracy = correct_predictions / total_samples
    return total_loss / len(dataloader), accuracy, batch_losses, batch_aucs

# 5. Predict Entire Dataset
def predict_entire_dataset(model, df, tokenizer, max_len, batch_size, device):
    texts = df['data'].tolist()
    labels = df['label'].tolist()
    dataset = TextDataset(texts, labels, tokenizer, max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size)

    model.eval()
    all_predictions, all_probabilities = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting entire dataset"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            batch_predictions = torch.argmax(logits, dim=1)
            probs = torch.nn.functional.softmax(logits, dim=1)

            all_predictions.extend(batch_predictions.cpu().numpy())
            all_probabilities.extend(probs.cpu().numpy())

    return all_predictions, all_probabilities


def train_only_and_save(name, train_data, disable_bar=False, epochs=1, batch_size=64):
    save_path = name + ".pth"
    max_len = 512
    lr = 2e-5

    train_texts, train_labels = train_data['data'].tolist(), train_data['label'].tolist()
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)
    # # Freeze all parameters
    # for param in model.bert.parameters():
    #     param.requires_grad = False

    # # Unfreeze the last two encoder layers
    # for layer in model.bert.encoder.layer[-2:]:
    #     for param in layer.parameters():
    #         param.requires_grad = True

    # # Make sure the classification head is trainable
    # for param in model.classifier.parameters():
    #     param.requires_grad = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    class_weights = torch.tensor(
        compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels),
        dtype=torch.float
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    num_training_steps = len(train_dataloader) * epochs
    num_warmup_steps = int(0.1 * num_training_steps)  # 10% warmup
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

    for epoch in range(epochs):
        print(f"\n🚀 Training Epoch {epoch + 1}/{epochs}")
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0

        for batch in tqdm(train_dataloader, desc="Training", leave=False, disable=disable_bar):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = torch.nn.CrossEntropyLoss(weight=class_weights)(outputs.logits, labels)
            total_loss += loss.item()
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            lr_scheduler.step()

            predictions = torch.argmax(outputs.logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)

        epoch_loss = total_loss / len(train_dataloader)
        epoch_acc = correct_predictions / total_samples
        print(f"📉 Loss: {epoch_loss:.4f} | ✅ Accuracy: {epoch_acc:.4f}")

    # Save model weights
    torch.save(model.state_dict(), save_path)
    print(f"💾 Model saved to {save_path}")

    return save_path


def run_with_model_fre(pretrained_model_path, train_data=None, test_data=None, disable_bar=False):
    max_len = 512
    batch_size = 8
    epochs = 1
    lr = 2e-5

    train_texts, train_labels = train_data['data'].tolist(), train_data['label'].tolist()
    test_texts, test_labels = test_data['data'].tolist(), test_data['label'].tolist()

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)

    # Load weights from the pretrained model
    model.load_state_dict(torch.load(pretrained_model_path, map_location='cpu'))

    # Freeze all parameters
    for param in model.bert.parameters():
        param.requires_grad = False

    # Unfreeze the last two encoder layers
    for layer in model.bert.encoder.layer[-2:]:
        for param in layer.parameters():
            param.requires_grad = True

    # Make sure the classification head is trainable
    for param in model.classifier.parameters():
        param.requires_grad = True
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
    test_dataset = TextDataset(test_texts, test_labels, tokenizer, max_len)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    class_weights = torch.tensor(
        compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels),
        dtype=torch.float
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr)
    num_training_steps = len(train_dataloader) * epochs
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

    for epoch in range(epochs):
        print(f"\n🚀 Epoch {epoch + 1}/{epochs}")
        train_loss, train_accuracy, batch_losses_train, batch_aucs_train = train_model(
            model, train_dataloader, optimizer, lr_scheduler, device, class_weights,
            test_dataset, batch_size, disable_bar
        )

        print(f"📉 Train Loss: {train_loss:.4f} | ✅ Train Accuracy: {train_accuracy:.4f}")

    return batch_aucs_train

def run_with_model_train_only(pretrained_model_path, train_data=None, test_data=None, disable_bar=False, epochs=3, batch_size=64):
    """
    Train model without AUC evaluation during training (faster).
    Only evaluates AUC once at the end on test set.
    
    Args:
        pretrained_model_path: Path to pretrained model (or None to train from scratch)
        train_data: Training data DataFrame
        test_data: Test data DataFrame
        disable_bar: Disable progress bar
        epochs: Number of training epochs
        batch_size: Batch size for training
    
    Returns:
        final_auc: AUC score on test set after training
    """
    max_len = 512
    lr = 2e-5

    train_texts, train_labels = train_data['data'].tolist(), train_data['label'].tolist()
    test_texts, test_labels = test_data['data'].tolist(), test_data['label'].tolist()

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)

    if pretrained_model_path is not None:
        # Load weights from the pretrained model
        model.load_state_dict(torch.load(pretrained_model_path, map_location='cpu'))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
    test_dataset = TextDataset(test_texts, test_labels, tokenizer, max_len)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    class_weights = torch.tensor(
        compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels),
        dtype=torch.float
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    num_training_steps = len(train_dataloader) * epochs
    num_warmup_steps = int(0.1 * num_training_steps)
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

    for epoch in range(epochs):
        print(f"\n🚀 Epoch {epoch + 1}/{epochs}")
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0

        for batch in tqdm(train_dataloader, desc="Training", leave=False, disable=disable_bar):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = torch.nn.CrossEntropyLoss(weight=class_weights)(outputs.logits, labels)
            total_loss += loss.item()
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            lr_scheduler.step()

            predictions = torch.argmax(outputs.logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)

        epoch_loss = total_loss / len(train_dataloader)
        epoch_acc = correct_predictions / total_samples
        print(f"📉 Train Loss: {epoch_loss:.4f} | ✅ Train Accuracy: {epoch_acc:.4f}")

    # Evaluate AUC once at the end
    print("\n📊 Evaluating final AUC on test set...")
    final_auc = calculate_auc(model, test_dataset, device, batch_size)
    print(f"✅ Final Test AUC: {final_auc:.4f}")
    
    return final_auc


def run_with_model_das_weighted(pretrained_model_path, train_data=None, test_data=None, disable_bar=False, 
                                 epochs=3, batch_size=64, das_weighting_mode='linear', das_weight_scale=1.0):
    """
    Train model with DAS-based sample weighting during training.
    Samples with different DAS values have different influence on the training process.
    
    Args:
        pretrained_model_path: Path to pretrained model (or None to train from scratch)
        train_data: Training data DataFrame (must contain 'DAS' column)
        test_data: Test data DataFrame
        disable_bar: Disable progress bar
        epochs: Number of training epochs
        batch_size: Batch size for training
        das_weighting_mode: How to weight samples based on DAS:
            - 'linear': weight = DAS * das_weight_scale (higher DAS = more influence)
            - 'inverse_linear': weight = (1 - DAS) * das_weight_scale (lower DAS = more influence)
            - 'exponential': weight = exp(DAS * das_weight_scale) (exponentially favor high DAS)
            - 'inverse_exponential': weight = exp(-DAS * das_weight_scale) (exponentially favor low DAS)
            - 'squared': weight = DAS^2 * das_weight_scale (quadratically favor high DAS)
            - 'uniform': weight = 1.0 (no DAS weighting, same as run_with_model_train_only)
        das_weight_scale: Scaling factor for DAS weights (higher = stronger weighting effect)
    
    Returns:
        final_auc: AUC score on test set after training
    """
    max_len = 512
    lr = 2e-5

    # Validate DAS column exists
    if 'DAS' not in train_data.columns:
        raise ValueError("train_data must contain 'DAS' column for DAS-weighted training")

    train_texts = train_data['data'].tolist()
    train_labels = train_data['label'].tolist()
    train_das = train_data['DAS'].tolist()
    
    test_texts = test_data['data'].tolist()
    test_labels = test_data['label'].tolist()

    # Compute DAS-based sample weights
    train_das_array = np.array(train_das)
    
    if das_weighting_mode == 'linear':
        # Higher DAS = more weight
        sample_weights = train_das_array * das_weight_scale
    elif das_weighting_mode == 'inverse_linear':
        # Lower DAS = more weight (normalize DAS to [0,1] first)
        das_normalized = (train_das_array - train_das_array.min()) / (train_das_array.max() - train_das_array.min() + 1e-8)
        sample_weights = (1.0 - das_normalized) * das_weight_scale
    elif das_weighting_mode == 'exponential':
        # Exponentially favor high DAS
        sample_weights = np.exp(train_das_array * das_weight_scale)
    elif das_weighting_mode == 'inverse_exponential':
        # Exponentially favor low DAS
        sample_weights = np.exp(-train_das_array * das_weight_scale)
    elif das_weighting_mode == 'squared':
        # Quadratically favor high DAS
        sample_weights = (train_das_array ** 2) * das_weight_scale
    elif das_weighting_mode == 'uniform':
        # No DAS weighting
        sample_weights = np.ones_like(train_das_array)
    else:
        raise ValueError(f"Unknown das_weighting_mode: {das_weighting_mode}")
    
    # Normalize weights to sum to dataset size (keeps loss scale similar)
    sample_weights = sample_weights * len(sample_weights) / sample_weights.sum()
    
    print(f"\n{'='*80}")
    print(f"DAS-Weighted Training Configuration")
    print(f"{'='*80}")
    print(f"DAS Weighting Mode: {das_weighting_mode}")
    print(f"DAS Weight Scale: {das_weight_scale}")
    print(f"Sample Weights Stats:")
    print(f"  Min: {sample_weights.min():.4f}")
    print(f"  Max: {sample_weights.max():.4f}")
    print(f"  Mean: {sample_weights.mean():.4f}")
    print(f"  Std: {sample_weights.std():.4f}")
    print(f"DAS Stats:")
    print(f"  Min: {train_das_array.min():.4f}")
    print(f"  Max: {train_das_array.max():.4f}")
    print(f"  Mean: {train_das_array.mean():.4f}")
    print(f"{'='*80}\n")

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)

    if pretrained_model_path is not None:
        model.load_state_dict(torch.load(pretrained_model_path, map_location='cpu'))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
    test_dataset = TextDataset(test_texts, test_labels, tokenizer, max_len)

    # Use regular DataLoader (we'll apply weights in loss computation)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    # Compute class weights for label balancing
    class_weights = torch.tensor(
        compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels),
        dtype=torch.float
    ).to(device)

    # Convert sample weights to tensor
    sample_weights_tensor = torch.tensor(sample_weights, dtype=torch.float).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    num_training_steps = len(train_dataloader) * epochs
    num_warmup_steps = int(0.1 * num_training_steps)
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

    for epoch in range(epochs):
        print(f"\n🚀 Epoch {epoch + 1}/{epochs}")
        model.train()
        total_loss = 0
        total_weighted_loss = 0
        correct_predictions = 0
        total_samples = 0

        for batch_idx, batch in enumerate(tqdm(train_dataloader, desc="Training", leave=False, disable=disable_bar)):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            
            # Compute per-sample loss
            loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights, reduction='none')
            per_sample_loss = loss_fct(outputs.logits, labels)
            
            # Get DAS weights for this batch
            batch_start_idx = batch_idx * batch_size
            batch_end_idx = min(batch_start_idx + batch_size, len(sample_weights_tensor))
            batch_das_weights = sample_weights_tensor[batch_start_idx:batch_end_idx]
            
            # Apply DAS weights to loss
            weighted_loss = (per_sample_loss * batch_das_weights).mean()
            
            total_loss += per_sample_loss.mean().item()
            total_weighted_loss += weighted_loss.item()
            
            weighted_loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            lr_scheduler.step()

            predictions = torch.argmax(outputs.logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)

        epoch_loss = total_loss / len(train_dataloader)
        epoch_weighted_loss = total_weighted_loss / len(train_dataloader)
        epoch_acc = correct_predictions / total_samples
        print(f"📉 Unweighted Loss: {epoch_loss:.4f} | Weighted Loss: {epoch_weighted_loss:.4f} | ✅ Accuracy: {epoch_acc:.4f}")

    # Evaluate AUC once at the end
    print("\n📊 Evaluating final AUC on test set...")
    final_auc = calculate_auc(model, test_dataset, device, batch_size)
    print(f"✅ Final Test AUC: {final_auc:.4f}")
    
    return final_auc


def run_with_model(pretrained_model_path, train_data=None, test_data=None, disable_bar=False):
    max_len = 512
    batch_size = 64
    epochs = 3
    lr = 2e-5

    train_texts, train_labels = train_data['data'].tolist(), train_data['label'].tolist()
    test_texts, test_labels = test_data['data'].tolist(), test_data['label'].tolist()

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)

    if pretrained_model_path is not None:
        # Load weights from the pretrained model
        model.load_state_dict(torch.load(pretrained_model_path, map_location='cpu'))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
    test_dataset = TextDataset(test_texts, test_labels, tokenizer, max_len)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    class_weights = torch.tensor(
        compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels),
        dtype=torch.float
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr)
    num_training_steps = len(train_dataloader) * epochs
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

    all_batch_aucs = []
    for epoch in range(epochs):
        print(f"\n🚀 Epoch {epoch + 1}/{epochs}")
        train_loss, train_accuracy, batch_losses_train, batch_aucs_train = train_model(
            model, train_dataloader, optimizer, lr_scheduler, device, class_weights,
            test_dataset, batch_size, disable_bar
        )

        print(f"📉 Train Loss: {train_loss:.4f} | ✅ Train Accuracy: {train_accuracy:.4f}")
        all_batch_aucs.extend(batch_aucs_train)

    return all_batch_aucs


# 6. Run Function
def run(train_data=None, val_data=None, test_data=None, df=None, disable_bar=False, file_name=None, all_auc_epochs=[]):
    csv_path = 'data/corpora/hateval/hateval_process_labeled_2.csv'
    model_path = 'bert_model_hateval.pth'
    max_len = 512
    batch_size = 8
    epochs = 1
    lr = 2e-5

    if train_data is None:
        df = load_dataset(csv_path)
        train_data = df[df['split'] == 'train']
        val_data = df[df['split'] == 'val']
        test_data = df[df['split'] == 'test']

    train_texts, train_labels = train_data['data'].tolist(), train_data['label'].tolist()
    val_texts, val_labels = val_data['data'].tolist(), val_data['label'].tolist()
    test_texts, test_labels = test_data['data'].tolist(), test_data['label'].tolist()

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2, hidden_dropout_prob=0.3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_len)
    val_dataset = TextDataset(val_texts, val_labels, tokenizer, max_len)
    test_dataset = TextDataset(test_texts, test_labels, tokenizer, max_len)

    # IMPORTANT: disable shuffling
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    class_weights = torch.tensor(compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels), dtype=torch.float).to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    num_training_steps = len(train_dataloader) * epochs
    lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

    for epoch in range(epochs):
        print(f"\n🚀 Epoch {epoch + 1}/{epochs}")
        train_loss, train_accuracy, batch_losses_train, batch_aucs_train = train_model(
            model, train_dataloader, optimizer, lr_scheduler, device, class_weights,
            test_dataset, batch_size, disable_bar
        )

        print(f"📉 Train Loss: {train_loss:.4f} | ✅ Train Accuracy: {train_accuracy:.4f}")
        # print(f"📊 AUCs This Epoch: {batch_aucs_train}")
        all_auc_epochs.append(batch_aucs_train)

    # save_aucs_to_csv(all_auc_epochs, filename=file_name)
    return df, batch_aucs_train

# Example of how to construct epoch_data_list:
# Suppose you have a DataFrame 'val_set' and want 3 epochs, each with 500 samples in a specific order:
#
# samples_per_epoch = 500
# ordered_indices = val_set.sort_values(by='DAS', ascending=False).index.tolist()
# epoch_data_list = [
#     val_set.loc[ordered_indices[:samples_per_epoch]],
#     val_set.loc[ordered_indices[samples_per_epoch:2*samples_per_epoch]],
#     val_set.loc[ordered_indices[2*samples_per_epoch:3*samples_per_epoch]]
# ]
#
# Then call:
# run_with_model_custom_epoch_orders(w_path, epoch_data_list, test_set, batch_size=32)

if __name__ == "__main__":
    run()
