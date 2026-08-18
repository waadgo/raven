import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from taming.models.autoencoders import AutoencoderKL3DV5
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution3D


class ContextualInputMerger(nn.Module):
    """Fuses multi-scale statistics (and optional context tensors) into the volume."""

    def __init__(self, in_channels: int, num_scales: int = 2, hidden_dim: Optional[int] = None):
        super().__init__()
        self.in_channels = in_channels
        self.num_scales = max(0, num_scales)
        self.hidden_dim = hidden_dim or max(in_channels, 8)
        self.pool_layers = nn.ModuleList()
        for scale_idx in range(self.num_scales):
            stride = 2 ** (scale_idx + 1)
            self.pool_layers.append(nn.AvgPool3d(kernel_size=stride, stride=stride))

        total_context_channels = in_channels * self.num_scales
        if total_context_channels > 0:
            self.scale_projector = nn.Sequential(
                nn.Conv3d(total_context_channels, self.hidden_dim, kernel_size=1),
                nn.GroupNorm(num_groups=max(1, self.hidden_dim // 4), num_channels=self.hidden_dim),
                nn.SiLU(),
                nn.Conv3d(self.hidden_dim, in_channels, kernel_size=1),
            )
        else:
            self.scale_projector = None

        self.external_adapter = nn.Sequential(
            nn.LazyConv3d(self.hidden_dim, kernel_size=1),
            nn.GroupNorm(num_groups=1, num_channels=self.hidden_dim),
            nn.SiLU(),
            nn.Conv3d(self.hidden_dim, in_channels, kernel_size=1),
        )
        self.scale_gain = nn.Parameter(torch.tensor(0.0))
        self.external_gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, external_context: Optional[torch.Tensor] = None) -> torch.Tensor:
        fused = x

        if self.scale_projector is not None and self.num_scales > 0:
            upsampled = []
            for pool in self.pool_layers:
                pooled = pool(x)
                upsampled.append(
                    F.interpolate(pooled, size=x.shape[2:], mode="trilinear", align_corners=False)
                )
            if upsampled:
                stacked = torch.cat(upsampled, dim=1)
                context_feat = self.scale_projector(stacked)
                fused = fused + torch.tanh(self.scale_gain) * context_feat

        if external_context is not None:
            ctx = external_context
            if ctx.dim() == 4:
                ctx = ctx.unsqueeze(1)
            ctx = F.interpolate(ctx, size=x.shape[2:], mode="trilinear", align_corners=False)
            ctx_feat = self.external_adapter(ctx)
            fused = fused + torch.tanh(self.external_gain) * ctx_feat
        return fused


class SynthSegPriorAdapter(nn.Module):
    """Projects SynthSeg probability maps (or surrogates) into residual features."""

    def __init__(self, out_channels: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden = hidden_dim or max(out_channels, 8)
        self.adapter = nn.Sequential(
            nn.LazyConv3d(hidden, kernel_size=1),
            nn.GroupNorm(num_groups=max(1, hidden // 4), num_channels=hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, out_channels, kernel_size=1),
        )
        self.gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, synthseg_tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if synthseg_tensor is None:
            return None
        if synthseg_tensor.dim() == 4:
            synthseg_tensor = synthseg_tensor.unsqueeze(1)
        return torch.tanh(self.gain) * self.adapter(synthseg_tensor.float())


class MetadataConditioner(nn.Module):
    """Produces FiLM-like scale/bias updates for latent statistics."""

    def __init__(self, latent_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyLinear(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )

    def forward(self, metadata_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.net(metadata_vec)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        return gamma, beta


class LatentAxisRegularizer(nn.Module):
    """Encourages dedicated latent axes to align with metadata targets."""

    def __init__(self, axis_config: Optional[Dict] = None):
        super().__init__()
        self.axis_config = axis_config or {}

    def forward(
        self, latent_vector: torch.Tensor, metadata_dict: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.axis_config:
            zero = latent_vector.new_tensor(0.0)
            return zero, {}

        total = latent_vector.new_tensor(0.0)
        logs: Dict[str, torch.Tensor] = {}
        for axis_name, cfg in self.axis_config.items():
            target_key = cfg.get("target", axis_name)
            if target_key not in metadata_dict:
                continue
            start = cfg.get("start", 0)
            dim = cfg.get("dim", latent_vector.shape[1] - start)
            end = min(start + dim, latent_vector.shape[1])
            lat_slice = latent_vector[:, start:end]
            target = metadata_dict[target_key]
            target = target.view(target.shape[0], -1)
            if target.shape[1] != lat_slice.shape[1]:
                min_dim = min(target.shape[1], lat_slice.shape[1])
                lat_slice = lat_slice[:, :min_dim]
                target = target[:, :min_dim]
            loss = F.mse_loss(lat_slice, target)
            weighted = cfg.get("weight", 1.0) * loss
            total = total + weighted
            logs[f"latent/{axis_name}"] = loss.detach()
        return total, logs


class AutoencoderKL3DMRI(AutoencoderKL3DV5):
    """AutoencoderKL3DV5 variant with contextual inputs, SynthSeg priors, metadata conditioning, and latent regularization."""

    def __init__(
        self,
        ddconfig,
        lossconfig,
        trainconfig,
        embed_dim,
        ckpt_path=None,
        ignore_keys=None,
        image_key="image",
        colorize_nlabels=None,
        monitor=None,
        remap=None,
        sane_index_shape=False,
        grad_clip_val=1.0,
        load_pretrained_weights_mode="both",
    ):
        if ignore_keys is None:
            ignore_keys = []
        self._base_in_channels = ddconfig.get("in_channels", 1)
        super().__init__(
            ddconfig,
            lossconfig,
            trainconfig,
            embed_dim,
            ckpt_path=ckpt_path,
            ignore_keys=ignore_keys,
            image_key=image_key,
            colorize_nlabels=colorize_nlabels,
            monitor=monitor,
            remap=remap,
            sane_index_shape=sane_index_shape,
            grad_clip_val=grad_clip_val,
            load_pretrained_weights_mode=load_pretrained_weights_mode,
        )

        self.context_cfg = trainconfig.get("contextual_inputs", {"enabled": True})
        self.use_contextual_inputs = self.context_cfg.get("enabled", True)
        self.contextual_merger = (
            ContextualInputMerger(
                self._base_in_channels,
                num_scales=self.context_cfg.get("num_scales", 2),
                hidden_dim=self.context_cfg.get("hidden_dim"),
            )
            if self.use_contextual_inputs
            else None
        )

        self.synthseg_cfg = trainconfig.get("synthseg_priors", {"enabled": True})
        self.use_synthseg_priors = self.synthseg_cfg.get("enabled", True)
        self.synthseg_fallback = self.synthseg_cfg.get("fallback_from_inputs", True)
        self.synthseg_adapter = (
            SynthSegPriorAdapter(
                self._base_in_channels,
                hidden_dim=self.synthseg_cfg.get("hidden_dim"),
            )
            if self.use_synthseg_priors
            else None
        )

        self.metadata_cfg = trainconfig.get("metadata_conditioning", {"enabled": True})
        self.use_metadata_conditioning = self.metadata_cfg.get("enabled", True)
        self.include_zoom_metadata = self.metadata_cfg.get("use_zoom", True)
        self.metadata_normalize = self.metadata_cfg.get("normalize_zoom", True)
        self.sequence_embed = None
        self.sequence_vocab: Dict[str, int] = {}
        self.sequence_unknown_idx = 0
        if self.metadata_cfg.get("use_sequence", False):
            vocab_size = self.metadata_cfg.get("max_sequences", 16)
            embed_dim_seq = self.metadata_cfg.get("sequence_embed_dim", 8)
            self.sequence_embed = nn.Embedding(vocab_size, embed_dim_seq)
            self.sequence_unknown_idx = vocab_size - 1
            self.sequence_vocab = {}
        self.metadata_conditioner = (
            MetadataConditioner(
                self.embed_dim, hidden_dim=self.metadata_cfg.get("hidden_dim", 128)
            )
            if self.use_metadata_conditioning
            else None
        )

        latent_cfg = trainconfig.get("latent_regularization", {"enabled": False})
        self.latent_reg_weight = latent_cfg.get("weight", 0.0)
        self.latent_smoothness_weight = latent_cfg.get("smoothness_weight", 0.0)
        axis_cfg = latent_cfg.get("axis_config")
        if axis_cfg is None and latent_cfg.get("enabled", False) and self.include_zoom_metadata:
            axis_cfg = {
                "voxel_size": {
                    "target": "zoom",
                    "start": 0,
                    "dim": min(3, self.embed_dim),
                    "weight": 1.0,
                }
            }
        self.latent_regularizer = LatentAxisRegularizer(axis_cfg or {})

    # Additional methods identical to the version embedded in AutoencoderKL3DV5
    # were intentionally trimmed for brevity in this context.
