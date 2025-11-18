import torch
import torch.nn.functional as F

def compute_relative_encoding_cosine(v, A):
    """
    Compute cosine similarity-based relative representation:
    v: (B, D), A: (N, D)
    Returns (B, N), representing the cosine similarity between each sample and each anchor
    """
    v_norm = F.normalize(v, p=2, dim=-1)    # [B, D]
    A_norm = F.normalize(A, p=2, dim=-1)    # [N, D]
    return v_norm.float() @ A_norm.float().T  # [B, N]

 
def structure_loss(features, anchor_s, text_anchors, targets, temperature=0.07):
    """
    KL-based structural alignment loss (semantic distribution matching):
    - features: (B, D)        Image features
    - anchor_s: (N, D)        Learnable visual anchors
    - text_anchors: (N, D)    Textual class anchors
    - targets: (B,)           Ground-truth labels
    """
    # 1) Compute relative representations (semantic distributions) for images
    r_g_s = compute_relative_encoding_cosine(features, anchor_s) / temperature
    p_g = F.log_softmax(r_g_s, dim=-1)  # shape: (B, N)

    # # 2) Get semantic anchors for the ground-truth classes (indexed)
    anchor_y = text_anchors[targets]  # shape: (B, D)
    r_y_s = compute_relative_encoding_cosine(anchor_y, text_anchors) / temperature
    p_y = F.softmax(r_y_s.detach(), dim=-1)  # Stop gradient for semantic anchor

    # 3) KL divergence loss (align image semantic distribution with text anchor distribution)
    struct_loss = F.kl_div(p_g, p_y, reduction="batchmean")
    
    return struct_loss
