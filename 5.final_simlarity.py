import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

def last_token_pool(last_hidden_states: torch.Tensor,
                 attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

def visualize_uniformity_analysis(sentence_templates, range_num, emb_model, output_path):
    """
    Analyze uniformity by comparing two sentence templates:
    1. Only numbers
    2. Contextual sentence with numbers
    
    Args:
        sentence_templates: List of two sentence templates
        range_num: Number range (0 to range_num-1)
        emb_model: Path to embedding model
        output_path: Path to save visualization
    """
    # Initialize model and tokenizer
    model = AutoModel.from_pretrained(emb_model, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(emb_model)
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    max_length = 512

    all_embeddings = []
    template_ids = []  # 0 for numbers only, 1 for contextual
    numbers = []

    # Process each sentence template
    for template_idx, template in enumerate(sentence_templates):
        print(f"\nProcessing template {template_idx+1}/{len(sentence_templates)}: '{template}'")
        
        sentences = [template.replace('***', str(i)) for i in range(range_num)]
        embeddings = []
        
        # Generate embeddings
        for i, sentence in enumerate(tqdm(sentences, desc="Encoding sentences")):
            batch_dict = tokenizer(sentence, max_length=max_length, padding=True, 
                                 truncation=True, return_tensors='pt').to(device)
            outputs = model(**batch_dict)
            embeddings_pooled = last_token_pool(outputs.last_hidden_state, 
                                              batch_dict['attention_mask'])
            emb = F.normalize(embeddings_pooled, p=2, dim=1)
            emb = emb.cpu().detach().numpy()
            embeddings.append(emb)
            all_embeddings.append(np.squeeze(emb))
            
            # Store template ID and number
            template_ids.append(template_idx)
            numbers.append(i)
    
    # Convert to numpy arrays
    all_embeddings = np.array(all_embeddings)
    template_ids = np.array(template_ids)
    numbers = np.array(numbers)

    # Create visualization - only similarity distribution
    plt.figure(figsize=(10, 6))
    
    # Custom colors with specified RGB values and adjusted transparency
    color_orange = (245/255, 135/255, 39/255)  # RGB: 245, 135, 39
    color_teal = (47/255, 87/255, 99/255)      # RGB: 47, 87, 99
    
    template_names = ['Numbers Only', 'Contextual Sentence']
    
    similarity_distributions = []
    
    for template_idx in range(len(sentence_templates)):
        mask = template_ids == template_idx
        template_embeddings = all_embeddings[mask]
        template_embeddings = template_embeddings[np.argsort(numbers[mask])]  # Sort by number
        
        # Compute adjacent similarities
        similarities = []
        for j in range(len(template_embeddings)-1):
            sim = cosine_similarity(template_embeddings[j:j+1], template_embeddings[j+1:j+2])[0][0]
            similarities.append(sim)
        
        similarity_distributions.append(similarities)
        
        # Plot histogram with adjusted transparency
        if template_idx == 0:
            # Numbers Only - Orange with higher transparency
            plt.hist(similarities, bins=30, alpha=0.5, color=color_orange, 
                    label=template_names[template_idx], density=False, edgecolor='darkorange', linewidth=0.8)
        else:
            # Contextual Sentence - Teal with higher transparency
            plt.hist(similarities, bins=30, alpha=0.5, color=color_teal, 
                    label=template_names[template_idx], density=False, edgecolor='darkcyan', linewidth=0.8)
    
    plt.xlabel('Cosine Similarity', fontsize=20)
    plt.ylabel('Frequency', fontsize=20)
    plt.xticks(fontsize=20)  # 设置x轴刻度数字字体大小
    plt.yticks(fontsize=20)  # 设置y轴刻度数字字体大小
    plt.legend(fontsize=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace('.pdf', '.png'))
    plt.close()
    
    print(f"\nSaved uniformity analysis to {output_path}")
    
    # Print statistics (only in console, not on plot)
    print("\nUniformity Statistics:")
    for i, sims in enumerate(similarity_distributions):
        mean_sim = np.mean(sims)
        std_sim = np.std(sims)
        print(f"{template_names[i]}:")
        print(f"  Mean similarity = {mean_sim:.6f}")
        print(f"  Standard deviation = {std_sim:.6f}")
        print(f"  Min = {np.min(sims):.6f}")
        print(f"  Max = {np.max(sims):.6f}")
        print()

# Example usage
if __name__ == "__main__":
    sentence_templates = [
        "***",  # Numbers only
        "The freezing and pledging party's largest shareholder, John Smith, holds a *** shareholding proportion."  # Contextual sentence
    ]
    
    visualize_uniformity_analysis(
        sentence_templates=sentence_templates,
        range_num=1000,  # Numbers 0-999
        emb_model='/home/nydeng/model_download/llm_base/Qwen_Qwen3-Embedding-8B',
        output_path='uniformity_similarity_only.pdf'
    )