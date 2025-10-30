import torch
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F

class RectangleAlibiPositionalBias(nn.Module):
    def __init__(self, heads, total_heads=None, learnable=False):
        super().__init__()
        self.heads = heads
        self.total_heads = total_heads if total_heads is not None else heads
        self.slopes = nn.Parameter(torch.arange(1, heads + 1).float().unsqueeze(-1).unsqueeze(-1), requires_grad=learnable)

    def forward(self, n, m):
        device = self.slopes.device  # Get the actual device dynamically

        iss = - torch.arange(n, device=device).unsqueeze(1)
        jss = - torch.arange(m, device=device).unsqueeze(0)

        bias = (iss / n - jss / m) * (iss / n > jss / m) + (-iss / n + jss / m) * (iss / n < jss / m)

        bias = bias.unsqueeze(0).repeat(self.heads, 1, 1) * self.slopes
        bias = torch.cat((bias, torch.zeros(self.total_heads - self.heads, n, m, device=device)), dim=0)
        
        return bias
        
class GeometryAwareAlibiPositionalBias(nn.Module):
    def __init__(self, heads, total_heads=None, learnable=False):
        super().__init__()
        self.heads = heads
        self.total_heads = total_heads if total_heads is not None else heads
        self.slopes = nn.Parameter(torch.arange(1, heads + 1).float().unsqueeze(-1).unsqueeze(-1), requires_grad=learnable)

    def forward(self, qcoords, kvcoords):
        device = self.slopes.device  # Get the actual device dynamically
        b = kvcoords.shape[0]
        x = kvcoords.shape[1]

        bias = torch.cdist(qcoords, kvcoords, p=2).clamp(min=1e-6) # B LQ LKV
        bias = bias.unsqueeze(1).repeat(1, self.heads, 1, 1) * self.slopes # B H LQ LKV
        
        bias = torch.cat((bias, torch.zeros(b, self.total_heads - self.heads, bias.shape[-2], bias.shape[-1], device=device)), dim=1)
        
        return bias

class GEGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim = 1)
        return F.gelu(gate) * x

class Physics_Attention_Structured_Mesh_1D(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=64, kernel=3, alibi_heads=0):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.alibi_heads = alibi_heads
        self.heads = heads
        self.slice_num = slice_num
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)
        self.dropout_p = dropout

        self.in_project_x = nn.Conv1d(dim, inner_dim, kernel_size=kernel, padding=kernel // 2)
        self.in_project_fx = nn.Conv1d(dim, inner_dim, kernel_size=kernel, padding=kernel // 2)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)

        self.to_qkv = nn.Linear(dim_head, 3 * dim_head, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
        if self.alibi_heads:
            self.rel_pos_bias = RectangleAlibiPositionalBias(self.alibi_heads, heads)
            
    def forward(self, x):
        B, N, C = x.shape
        H = self.heads
        D = self.dim_head
        G = self.slice_num

        x = x.transpose(1, 2)  # B C L
        fx_mid = self.in_project_fx(x)  # B H*D L
        x_mid = self.in_project_x(x)   # B H*D L

        # Convert to (B, H, N, D)
        fx_mid = fx_mid.transpose(1, 2).contiguous().reshape(B, N, H, D).transpose(1, 2)
        x_mid = x_mid.transpose(1, 2).contiguous().reshape(B, N, H, D).transpose(1, 2)

        slice_logits = self.in_project_slice(x_mid) / torch.clamp(self.temperature, 0.1, 5.0)  # B H N G
        slice_weights = F.softmax(slice_logits, dim=-1)
        slice_norm = slice_weights.sum(dim=2, keepdim=True) + 1e-5
        
        slice_token = fx_mid.transpose(-1, -2) @ slice_weights  # [B, H, D, G]
        slice_token = (slice_token / slice_norm).transpose(-1, -2)  # [B, H, G, D]

        qkv = self.to_qkv(slice_token)  # B H G 3*D
        q, k, v = qkv.chunk(3, dim=-1)

        pos_bias = self.rel_pos_bias(q.shape[-2], k.shape[-2]) if self.alibi_heads else None
        
        out_slice = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p)
        out_x = out_slice.transpose(-1, -2) @ slice_weights.transpose(-1, -2)  # B H D N
        out_x = out_x.transpose(1, 2).contiguous().reshape(B, N, H * D)
        return self.to_out(out_x)

class Physics_Attention_Structured_Mesh_2D(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=64, kernel=3, alibi_heads=0):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.slice_num = slice_num
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)
        self.dropout_p = dropout
        self.alibi_heads = alibi_heads

        self.in_project_x = nn.Conv2d(dim, inner_dim, kernel_size=kernel, padding=kernel // 2)
        self.in_project_fx = nn.Conv2d(dim, inner_dim, kernel_size=kernel, padding=kernel // 2)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)

        self.to_qkv = nn.Linear(dim_head, 3 * dim_head, bias=False)

        if self.alibi_heads:
            self.rel_pos_bias = RectangleAlibiPositionalBias(self.alibi_heads, heads)
            
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        x: B, H, W, C
        """
        B, H, W, C = x.shape
        N = H * W
        Hn = self.heads
        D = self.dim_head
        G = self.slice_num

        x = x.permute(0, 3, 1, 2)  # B C H W

        fx_mid = self.in_project_fx(x)  # B H*D H W
        x_mid = self.in_project_x(x)

        fx_mid = fx_mid.permute(0, 2, 3, 1).reshape(B, N, Hn, D).transpose(1, 2)  # B H N D
        x_mid = x_mid.permute(0, 2, 3, 1).reshape(B, N, Hn, D).transpose(1, 2)    # B H N D

        slice_logits = self.in_project_slice(x_mid) / torch.clamp(self.temperature, 0.1, 5.0)  # B H N G
        slice_weights = F.softmax(slice_logits, dim=-1)

        slice_norm = slice_weights.sum(dim=2, keepdim=True) + 1e-5
        slice_token = fx_mid.transpose(-1, -2) @ slice_weights  # B H D G
        slice_token = (slice_token / slice_norm).transpose(-1, -2)  # B H G D

        qkv = self.to_qkv(slice_token)  # B H G 3*D
        q, k, v = qkv.chunk(3, dim=-1)

        pos_bias = self.rel_pos_bias(q.shape[-2], k.shape[-2]) if self.alibi_heads else None

        out_slice = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p)
        out_x = out_slice.transpose(-1, -2) @ slice_weights.transpose(-1, -2)  # B H D N
        out_x = out_x.transpose(1, 2).contiguous().reshape(B, N, Hn * D)
        return self.to_out(out_x).reshape(B, H, W, -1)

class CrossAttention(nn.Module):
    """
    Standard scaled dot product attention
    
    in_dim: input dimension
    out_dim: output dimension
    heads: number of head representations
    dim_head: number of dimension for each head
    dropout: dropout ratio
    """
    def __init__(
        self, query_dim, key_dim, value_dim, out_dim, heads=8, dim_head=64, dropout=0, alibi_heads=0, qk_norm = True):
        super().__init__()
        inner_dim = dim_head * heads
        self.scale = dim_head**-0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(key_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(value_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, out_dim)

        self.q_norm = nn.LayerNorm(dim_head, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim_head, eps=1e-6) if qk_norm else nn.Identity()

        self.resid_drop = nn.Dropout(dropout)
        self.alibi_heads = alibi_heads
        if self.alibi_heads:
            self.rel_pos_bias = GeometryAwareAlibiPositionalBias(alibi_heads, heads)
        
        self.to_out = nn.Linear(inner_dim, out_dim)

        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, k, v, q_coords, kv_coords, mask=None):
        h = self.heads
        b, n, d = x.shape

        q = self.to_q(x)
        k = self.to_k(k)
        v = self.to_v(v)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        q = self.q_norm(q).to(q.dtype)
        k = self.k_norm(k).to(q.dtype)
        
        pos_bias = torch.zeros((b, h, q.shape[-2], k.shape[-2]), device=q.device)
        
        if self.alibi_heads:
            pos_bias = self.rel_pos_bias(q_coords, kv_coords)

        scores = F.scaled_dot_product_attention(q, k, v, attn_mask=pos_bias ,dropout_p=self.attn_drop)

        out = rearrange(scores, "b h n d -> b n (h d)", h=h)
        return self.resid_drop(self.to_out(out))