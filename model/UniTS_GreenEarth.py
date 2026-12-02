import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from einops import rearrange, repeat
from timm.models.vision_transformer import Mlp, PatchEmbed

# the xformers lib allows less memory, faster training and inference
try:
    import xformers
    import xformers.ops
except:
    XFORMERS_IS_AVAILBLE = False

class GeoPositionEncoder(nn.Module):
    def __init__(self, hidden_dim=384, rff_dim=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rff_dim = rff_dim if rff_dim is not None else hidden_dim // 2 
        
        self.B = nn.Parameter(torch.randn(2, self.rff_dim) * 0.1)
        
        self.proj = nn.Linear(6 * self.rff_dim, hidden_dim)
    
    def forward(self, lon_lat):
        """
        lon_lat: torch.Tensor, shape=(batch_size, 2), [:, 0]-longitude, [:, 1]-latitude
        """
        lon = lon_lat[:, 0]
        lat = lon_lat[:, 1]
        
        lon_norm = (lon + 180) / 360 
        lat_norm = (lat + 90) / 180
        
        pos = torch.stack([lon_norm, lat_norm], dim=1) 
        proj = torch.matmul(pos, self.B) 
        rff_enc = torch.cat([torch.sin(proj), torch.cos(proj)], dim=1)
        
        angles = torch.arange(self.rff_dim, device=lon_lat.device) * (1.0 / (10000 ** (torch.arange(self.rff_dim, device=lon_lat.device) / self.rff_dim)))
        sc_enc = torch.cat([
            torch.sin(lon_norm.unsqueeze(1) * angles.unsqueeze(0)),
            torch.cos(lon_norm.unsqueeze(1) * angles.unsqueeze(0)),
            torch.sin(lat_norm.unsqueeze(1) * angles.unsqueeze(0)),
            torch.cos(lat_norm.unsqueeze(1) * angles.unsqueeze(0)),
        ], dim=1)
        
        combined = torch.cat([rff_enc, sc_enc], dim=1)
        embedded = self.proj(combined) 
        return embedded
    
class PositionalEncoder(nn.Module):
    """
    Modified from https://github.com/VSainteuf/utae-paps/blob/main/src/backbones/positional_encoding.py
    """
    def __init__(self, d: int, T: int = 1000, repeat: int | None = None, offset: int = 0):
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        self.denom = torch.pow(
            T, 2 * torch.div(torch.arange(offset, offset + d).float(), 2, rounding_mode='floor') / d
        )
        self.updated_location = False

    def forward(self, batch_positions):
        if not self.updated_location:
            self.denom = self.denom.to(batch_positions.device)
            self.updated_location = True

        # B x T x C, where B is equal to batch_size * H * W
        sinusoid_table = (
            batch_positions[:, :, None] / self.denom[None, None, :]
        )
        sinusoid_table[:, :, 0::2] = torch.sin(sinusoid_table[:, :, 0::2])  # dim 2i
        sinusoid_table[:, :, 1::2] = torch.cos(sinusoid_table[:, :, 1::2])  # dim 2i+1

        if self.repeat is not None:
            sinusoid_table = torch.cat(
                [sinusoid_table for _ in range(self.repeat)], dim=-1
            )

        return sinusoid_table
    
def angle_transform(x, sin, cos):
    if len(x.shape) == 4:
        x1 = x[:, :, :, ::2]
        x2 = x[:, :, :, 1::2]
    elif len(x.shape) == 5:
        x1 = x[:, :, :, :, ::2]
        x2 = x[:, :, :, :, 1::2]

    return (x * cos) + (torch.stack([-x2, x1], dim=-1).flatten(-2) * sin)



class STM(nn.Module):
    def __init__(self, embed_dim, num_heads, initial_value, heads_range):
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.weight = nn.Parameter(torch.ones(2, 1, 1, 1), requires_grad=True)
        decay = torch.log(
            1 - 2 ** (-initial_value - heads_range * torch.arange(num_heads, dtype=torch.float) / num_heads)
        )
        self.register_buffer("angle", angle)
        self.register_buffer("decay", decay)

    def generate_spa_decay(self, H: int, W: int, depth_grid):
        """
        generate 2d decay mask, the result is (HW)*(HW)
        H, W are the numbers of patches at each column and row
        """
        B, _, H, W = depth_grid.shape
        grid_d = depth_grid.reshape(B, H * W, -1)
        # mask_d = grid_d[:, :, None, :] - grid_d[:, None, :, :]
        mask_d = torch.sum(grid_d[:, :, None, :] - grid_d[:, None, :, :], -1).unsqueeze(-1) / (H * W)
        mask_d = (mask_d.abs()).sum(dim=-1)
        mask_d = mask_d.unsqueeze(1) * self.decay[None, :, None, None]
        return mask_d

    def generate_2dpos_decay(self, H: int, W: int):
        """
        generate 2d decay mask, the result is (HW)*(HW)
        H, W are the numbers of patches at each column and row
        """
        index_h = torch.arange(H).to(self.decay)
        index_w = torch.arange(W).to(self.decay)
        grid = torch.meshgrid([index_h, index_w], indexing='xy') 
        grid = torch.stack(grid, dim=-1).reshape(H * W, 2)
        mask = grid[:, None, :] - grid[None, :, :]
        mask = (mask.abs()).sum(dim=-1)
        mask = mask * self.decay[:, None, None]
        return mask
    
    def generate_temp_decay(self, T, depth_grid):
        """
        generate 1d depth decay mask, the result is l*l
        """
        # mask = depth_grid[:, :, :, :, None] - depth_grid[:, :, :, None, :]
        mask = torch.sum(depth_grid[:, :, :, None] - depth_grid[:, :, None, :], 1).unsqueeze(1) / depth_grid.shape[1]
        mask = mask.abs()
        mask = mask * self.decay[:, None, None]
        # assert mask.shape[2:] == (W, H, H)
        return mask

    def generate_1d_decay(self, l: int):
        """
        generate 1d decay mask, the result is l*l
        """
        index = torch.arange(l).to(self.decay)
        mask = index[:, None] - index[None, :]
        mask = mask.abs()
        mask = mask * self.decay[:, None, None]
        return mask

    def forward(self, HW_tuple, depth_map, flag='spatial'):
        """
        depth_map: depth patches
        HW_tuple: (H, W)
        H * W == l
        """

        if flag == 'spatial':
            index = torch.arange(HW_tuple[0] * HW_tuple[1]).to(self.decay)
            sin = torch.sin(index[:, None] * self.angle[None, :])
            sin = sin.reshape(HW_tuple[0], HW_tuple[1], -1)
            cos = torch.cos(index[:, None] * self.angle[None, :])
            cos = cos.reshape(HW_tuple[0], HW_tuple[1], -1)
            mask = self.generate_2dpos_decay(HW_tuple[0], HW_tuple[1])

            mask_d = self.generate_spa_decay(HW_tuple[0], HW_tuple[1], depth_map) # torch.Size([8, 6, 1024, 1024])
            mask = self.weight[0] * mask + self.weight[1] * mask_d

            geo_prior = ((sin, cos), mask)
        elif flag == 'temporal':
            index = torch.arange(HW_tuple).to(self.decay)
            sin = torch.sin(index[:, None] * self.angle[None, :])
            sin = sin.reshape(HW_tuple, -1)
            cos = torch.cos(index[:, None] * self.angle[None, :])
            cos = cos.reshape(HW_tuple, -1)
            mask = self.generate_1d_decay(HW_tuple)

            mask_d = self.generate_temp_decay(HW_tuple, depth_map)
            mask = self.weight[0] * mask.unsqueeze(0) + self.weight[1] * mask_d

            geo_prior = ((sin, cos), mask)

        return geo_prior

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class FloatGroupNorm(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.to(self.bias.dtype)).type(x.dtype)

def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module

class ACor(nn.Module):
    def __init__(self, flow_in_channel=128, out_channels=1152, flag='spatial'):
        super().__init__()
        self.out_channels = out_channels
        if flag == 'spatial':
            self.flow_gamma_spatial = zero_module(
                nn.Conv2d(flow_in_channel, self.out_channels, 3, padding=1)
            )
            self.flow_beta_spatial = zero_module(
                nn.Conv2d(flow_in_channel, self.out_channels, 3, padding=1)
            )
        elif flag == 'temporal':
            self.flow_gamma_temporal = zero_module(
                nn.Conv1d(
                    flow_in_channel,
                    self.out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                )
            )

            self.flow_beta_temporal = zero_module(
                nn.Conv1d(
                    flow_in_channel,
                    self.out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                )
            )
        self.flow_cond_norm = FloatGroupNorm(32, self.out_channels)
    
    def forward(self, h, flow, T, flag='spatial'):
        if flow is not None:
            if flag == 'spatial':
                gamma_flow = self.flow_gamma_spatial(flow)
                beta_flow = self.flow_beta_spatial(flow)
            elif flag == 'temporal':
                gamma_flow = rearrange(flow, "(b f) c h w -> (b h w) c f", f=T)
                beta_flow = rearrange(flow, "(b f) c h w -> (b h w) c f", f=T)
                _, _, hh, wh = flow.shape
                gamma_flow = self.flow_gamma_temporal(gamma_flow)
                beta_flow = self.flow_beta_temporal(beta_flow)
                gamma_flow = rearrange(gamma_flow, "(b h w) c f -> (b f) c h w", h=hh, w=wh)
                beta_flow = rearrange(beta_flow, "(b h w) c f -> (b f) c h w", h=hh, w=wh)
            h = h + self.flow_cond_norm(h) * gamma_flow + beta_flow
        return h
    
#################################################################################
#                         Attention Layers from TIMM                            #
#################################################################################

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0., use_lora=False, attention_mode='math'):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.attention_mode = attention_mode
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, aux_prior=None):
        B, N, C = x.shape
        if aux_prior: (sin, cos), mask = aux_prior
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)
        
        if self.attention_mode == 'xformers': # cause loss nan while using with amp
            # https://github.com/facebookresearch/xformers/blob/e8bd8f932c2f48e3a3171d06749eecbbf1de420c/xformers/ops/fmha/__init__.py#L135
            q_xf = q.transpose(1,2).contiguous()
            k_xf = k.transpose(1,2).contiguous()
            v_xf = v.transpose(1,2).contiguous()
            x = xformers.ops.memory_efficient_attention(q_xf, k_xf, v_xf).reshape(B, N, C)

        elif self.attention_mode == 'flash':
            # cause loss nan while using with amp
            # Optionally use the context manager to ensure one of the fused kerenels is run
            with torch.backends.cuda.sdp_kernel(enable_math=False):
                x = torch.nn.functional.scaled_dot_product_attention(q, k, v).reshape(B, N, C) # require pytorch 2.0

        elif self.attention_mode == 'math':
            attn = (q @ k.transpose(-2, -1)) * self.scale
            if aux_prior:
                attn = (attn + mask).softmax(dim=-1)
            else:
                attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)

        else:
            raise NotImplemented

        x = self.proj(x)
        x = self.proj_drop(x)
        return x

#################################################################################
#                          Embedding Layers for Timesteps                       #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t, use_fp16=False):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        if use_fp16:
            t_freq = t_freq.to(dtype=torch.float16)
        t_emb = self.mlp(t_freq)
        return t_emb

#################################################################################
#                                 Core UniTS Model                                #
#################################################################################

class TransformerBlock(nn.Module):
    """
    A spatio-temporal block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, num_frames=16, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.num_frames = num_frames
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        self.STM = STM(hidden_size, num_heads, 6, 6)

    def forward(self, x, c, cond, aux_data, fuser, shape, flag='spatial', lon_lat=None, date=None, x_meso_emb=None, forecast=False):
        B, T, C, H, W  = shape[0], shape[1], shape[2], shape[3], shape[4]
        aux_data = F.interpolate(aux_data, size=(H, W), mode="bilinear", align_corners=False) # torch.Size([8, 2, 32, 32])
        if cond is not None:
            if flag == 'spatial':
                h = rearrange(x, "(B T) (H W) C -> (B T) C H W", B=B, T=T, H=H, W=W) # torch.Size([8, 384, 32, 32])
                cond = rearrange(cond, "(B T) (H W) C -> (B T) C H W", B=B, T=T, H=H, W=W)  # torch.Size([8, 384, 32, 32])
                h = fuser(h, cond, T, flag)
                x = rearrange(h, "(B T) C H W -> (B T) (H W) C ", B=B, T=T, H=H, W=W)
                if lon_lat is not None: x = x + lon_lat
            elif flag == 'temporal':
                if date is not None: x = x + x_meso_emb + date
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        if flag == 'spatial':
            aux_prior = self.STM((H, W), aux_data, flag)
        elif flag == 'temporal':
            aux_prior = None

        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), aux_prior)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class UniTS(nn.Module):
    """
    Diffusion Transformer with Spatio-temporal Block.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        out_channels=4,
        cond_in_channels=2,
        conddem_in_channels=5,
        condmeso_in_channel=24,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        num_frames=16,
        attention_mode='math',
        forecast=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_frames = num_frames
        self.forecast = forecast

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.cond_embedder = PatchEmbed(input_size, patch_size, cond_in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.date_embedder = PositionalEncoder(hidden_size, T=10000)
        self.Geo_embedder = GeoPositionEncoder(hidden_size)
        self.cond_dem_embedder = PatchEmbed(input_size, patch_size, conddem_in_channels, hidden_size, bias=True)
        self.cond_eobs_embedder = nn.Sequential(
                                            nn.SiLU(),
                                            nn.Linear(condmeso_in_channel, hidden_size, bias=True)
                                            )
        
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        self.temp_embed = nn.Parameter(torch.zeros(1, num_frames+1, hidden_size), requires_grad=False)
        self.hidden_size =  hidden_size

        self.ACor_spa = nn.ModuleList([ACor(hidden_size, hidden_size, flag='spatial') for _ in range(depth//2)])
        self.ACor_temp = nn.ModuleList([ACor(hidden_size, hidden_size, flag='temporal') for _ in range(depth//2)])

        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, num_frames, mlp_ratio=mlp_ratio, attention_mode=attention_mode) for _ in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0)) # torch.Size([1, 1024, 384])

        temp_embed = get_1d_sincos_temp_embed(self.temp_embed.shape[-1], self.temp_embed.shape[-2])
        self.temp_embed.data.copy_(torch.from_numpy(temp_embed).float().unsqueeze(0)) # torch.Size([1, 8, 384])

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)
        w = self.cond_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.cond_embedder.proj.bias, 0)
        w = self.cond_dem_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.cond_dem_embedder.proj.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.cond_eobs_embedder[1].weight, std=0.02)

        # Zero-out adaLN modulation layers in spatio-temporal blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    # @torch.cuda.amp.autocast()
    # @torch.compile
    def forward(self, 
                x, 
                t, 
                cond=None,
                cond_eobs=None,
                cond_dem=None,
                date=None,
                lon_lat=None,
                use_fp16=False):
        """
        Forward pass of UniTS.
        x: (N, T, C, H, W) tensor of noise time series inputs
        cond: (N, T, C_con, H, W) tensor of condition time series inputs
        date: (N, T) tensor of metadata date list time series inputs
        if forecast:
            x: (N, T_fut, C, H, W) tensor of noise time series inputs
            cond: (N, T_his, C_con, H, W) tensor of condition time series inputs
            date: (N, T_fut) tensor of metadata date list time series inputs
        lon_lat: (N, 2) tensor of metadata lon.&lat. inputs
        t: (N,) tensor of diffusion timesteps
        if seg:
            date: None
            lon_lat: None
        """
        if use_fp16:
            x = x.to(dtype=torch.float16)

        shape = list(x.shape)
        shape[1] += 1 
        cond_frames = cond.shape[1] + 1
        batches, _, _, h, w = x.shape
        x = rearrange(x, 'b f c h w -> (b f) c h w') # torch.Size([8, 1024, 384])
        x = self.x_embedder(x) + self.pos_embed  
        t = self.t_embedder(t, use_fp16=use_fp16)  # torch.Size([1, 384])   
        shape[-2] = shape[-1] = int(x.shape[1] ** 0.5)   # shape [1, 8, 10, 32, 32]           
        timestep_spatial = repeat(t, 'n d -> (n c) d', c=self.temp_embed.shape[1]) # torch.Size([8, 384])
        timestep_temp = repeat(t, 'n d -> (n c) d', c=self.pos_embed.shape[1]) # torch.Size([1024, 384])
        if self.forecast: timestep_spatial_cond = repeat(t, 'n d -> (n c) d', c=cond_frames) 

        if cond is not None:
            cond = rearrange(cond, 'b f c h w -> (b f) c h w')
            aux_data = cond[:,[0,1,2]]
            aux_data = rearrange(aux_data, '(b f) c h w  -> b f c h w', b=batches, f=self.temp_embed.shape[1]-1)
            aux_data = torch.cat((aux_data , aux_data.mean(dim=1).unsqueeze(1)), dim=1)
            aux_data = rearrange(aux_data, 'b f c h w -> (b f) c h w')

            cond = self.cond_embedder(cond) + self.pos_embed 
            cond_dem = self.cond_dem_embedder(cond_dem)
            x = rearrange(x, '(b f) hw c  -> b f hw c', b=batches, f=self.temp_embed.shape[1]-1)
            x = torch.cat((x , cond_dem.unsqueeze(1)), dim=1)
            x = rearrange(x, 'b f hw c -> (b f) hw c')
            cond = rearrange(cond, '(b f) hw c  -> b f hw c', b=batches, f=self.temp_embed.shape[1]-1)
            cond = torch.cat((cond , cond_dem.unsqueeze(1)), dim=1)
            cond = rearrange(cond, 'b f hw c -> (b f) hw c')

            cond_eobs_mean = cond_eobs[:, :self.num_frames].mean(dim=1).unsqueeze(1)
            x_eobs_mean = cond_eobs[:, self.num_frames:].mean(dim=1).unsqueeze(1)
            cond_eobs_emb = self.cond_eobs_embedder(torch.cat((cond_eobs[:, :self.num_frames], cond_eobs_mean), dim=1))
            x_eobs_emb = self.cond_eobs_embedder(torch.cat((cond_eobs[:, self.num_frames:], x_eobs_mean), dim=1))
            cond_eobs_emb = repeat(cond_eobs_emb, 'n f d -> (n hw) f d', hw=(h//self.patch_size)*(w//self.patch_size)) 
            x_eobs_emb = repeat(x_eobs_emb, 'n f d -> (n hw) f d', hw=(h//self.patch_size)*(w//self.patch_size)) 

        if date is not None:
            date = self.date_embedder(torch.cat((date, date[:, -1].unsqueeze(1)), dim=1))
            date = repeat(date, 'b t c -> (b h w) t c', h=h//self.patch_size, w=w//self.patch_size)

        if lon_lat is not None:
            lon_lat = self.Geo_embedder(lon_lat) # torch.Size([1, 384])
            lon_lat = repeat(lon_lat, 'n d -> (n c) 1 d', c=self.temp_embed.shape[1]) # torch.Size([8, 1, 384])

        for i in range(0, len(self.blocks), 2):
            spatial_block, temp_block = self.blocks[i:i+2]
            spatial_fuser, temp_fuser = self.ACor_spa[i//2], self.ACor_temp[i//2]
            c = timestep_spatial
            x  = spatial_block(x, c, cond, aux_data, spatial_fuser, shape, 'spatial', lon_lat=lon_lat)

            # Add Time Embedding
            x = rearrange(x, '(b f) t d -> (b t) f d', b=batches)
            cond = rearrange(cond, '(b f) t d -> (b t) f d', b=batches)
            if i == 0:
                x = x + self.temp_embed
            c = timestep_temp

            x = temp_block(x, c, cond, aux_data, temp_fuser, shape, 'temporal', date=date, x_meso_emb=x_eobs_emb, forecast=self.forecast)
            if self.forecast and i == len(self.blocks)-2:
                x = torch.cat((cond, x), dim=1)
            x = rearrange(x, '(b t) f d -> (b f) t d', b=batches)
            cond = rearrange(cond, '(b t) f d -> (b f) t d', b=batches)

        if self.forecast:
            c_his = rearrange(timestep_spatial_cond, '(n c) d -> n c d', c=cond_frames)
            c = rearrange(timestep_spatial, '(n c) d -> n c d', c=self.temp_embed.shape[1])
            # c = rearrange(torch.cat((c, c_his), dim=1), 'n c d -> (n c) d', c=self.temp_embed.shape[1]+cond_frames)
            c = rearrange(torch.cat((c_his, c), dim=1), 'n c d -> (n c) d', c=self.temp_embed.shape[1]+cond_frames)
        else:
            c = timestep_spatial
        x = self.final_layer(x, c)               
        x = self.unpatchify(x)                  
        x = rearrange(x, '(b f) c h w -> b f c h w', b=batches)
        return torch.cat((x[:,:self.num_frames], x[:,self.num_frames+1:-1]), dim=1)

#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################

def get_1d_sincos_temp_embed(embed_dim, length):
    pos = torch.arange(0, length).unsqueeze(1)
    return get_1d_sincos_pos_embed_from_grid(embed_dim, pos)

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h, indexing='xy')   # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0]) 
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1]) 

    emb = np.concatenate([emb_h, emb_w], axis=1)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega 

    pos = pos.reshape(-1)  
    out = np.einsum('m,d->md', pos, omega) 

    emb_sin = np.sin(out) 
    emb_cos = np.cos(out) 

    emb = np.concatenate([emb_sin, emb_cos], axis=1) 
    return emb

#################################################################################
#                                   UniTS Configs                               #
#################################################################################

def UniTS_L_4(**kwargs):
    return UniTS(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def UniTS_B_4(**kwargs):
    return UniTS(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def UniTS_S_4(**kwargs):
    return UniTS(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)


UniTS_models = {
    'UniTS-L/4':  UniTS_L_4,
    'UniTS-B/4':  UniTS_B_4,
    'UniTS-S/4':  UniTS_S_4,   
}

if __name__ == '__main__':

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    img = torch.randn(4, 8, 10, 128, 128).to(device)
    cond = torch.randn(4, 8, 12, 128, 128).to(device)
    t = torch.tensor([1, 2, 3, 4]).to(device)
    date = torch.tensor([[107, 195, 200, 215, 227, 240, 252, 265],
                         [ 72,  82, 132, 162, 177, 202, 222, 232],
                         [103, 113, 178, 198, 273, 318, 348, 358],
                         [  9,  29,  49,  59, 109, 149, 199, 219]]).to(device)
    
    lon_lat = torch.tensor([[117.5903, 6.2110],
                           [151.6833, -31.1890],
                           [32.2659, -1.7888],
                           [-60.5445, 1.1112]]).to(device)
    network = UniTS_S_4(input_size=128,in_channels=10,out_channels=10,cond_in_channels=12,num_frames=8, attention_mode='math').to(device)
    from thop import profile 
    flops, params = profile(network, inputs=(img, t, cond, date, lon_lat))
    print('FLOPs = ' + str(flops/1000**3) + 'G')
    print('Params = ' + str(params/1000**2) + 'M')
