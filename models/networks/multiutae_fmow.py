import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBlock, DownConvBlock, UpConvBlock
from .multiltae import MultiLTAE
from .multiutae_multihead_affinity import Temporal_Aggregator


class MultiUTAEFMoWBackbone(nn.Module):
    """
    MultiUTAE backbone for image classification (FMoW).
    With `in_features=224` (default), the backbone has ~3.1M parameters as described in
    CoDEx Sec. 3.3, and exposes multi-block encoder/decoder feature maps without
    hardcoding spatial resolutions.
    """

    def __init__(
        self,
        input_dim=3,
        in_features=224,
        str_conv_k=4,
        str_conv_s=2,
        str_conv_p=1,
        agg_mode="att_group",
        encoder_norm="group",
        n_head=16,
        d_k=4,
        pad_value=None,
        padding_mode="reflect",
        T=1000,
        offset=0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.in_features = in_features
        self.encoder_widths = [
            in_features // 2,
            in_features // 2,
            in_features // 2,
            in_features,
        ]
        self.decoder_widths = [
            in_features // 4,
            in_features // 4,
            in_features // 2,
            in_features,
        ]
        self.n_stages = len(self.encoder_widths)
        self.enc_dim = self.decoder_widths[0]
        self.pad_value = pad_value

        self.in_conv = ConvBlock(
            nkernels=[input_dim, self.encoder_widths[0], self.encoder_widths[0]],
            pad_value=pad_value,
            norm=encoder_norm,
            padding_mode=padding_mode,
        )
        self.down_blocks = nn.ModuleList(
            DownConvBlock(
                d_in=self.encoder_widths[i],
                d_out=self.encoder_widths[i + 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                pad_value=pad_value,
                norm=encoder_norm,
                padding_mode=padding_mode,
            )
            for i in range(self.n_stages - 1)
        )
        self.up_blocks = nn.ModuleList(
            UpConvBlock(
                d_in=self.decoder_widths[i],
                d_out=self.decoder_widths[i - 1],
                d_skip=self.encoder_widths[i - 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                norm="group",
                padding_mode=padding_mode,
            )
            for i in range(self.n_stages - 1, 0, -1)
        )
        self.temporal_encoder = MultiLTAE(
            in_channels=self.encoder_widths[-1],
            n_head=n_head,
            return_att=True,
            d_k=d_k,
            T=T,
            offset=offset,
        )
        self.temporal_aggregator = Temporal_Aggregator(mode=agg_mode)

    def forward(self, x, batch_positions=None):
        """
        Args:
            x: (B, T, C, H, W) or (B, C, H, W)
            batch_positions: (B, T) or None
        Returns:
            out: (B, T, decoder_widths[0], H, W)
            domain_feats: dict with 'input', 'encoder' (list), 'decoder' (list)
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)

        if batch_positions is None:
            batch_positions = torch.arange(
                x.shape[1], dtype=torch.long, device=x.device
            ).unsqueeze(0).expand(x.shape[0], -1)

        pad_mask = None
        if self.pad_value is not None:
            pad_mask = (x == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)

        out = self.in_conv.smart_forward(x)
        feature_maps = [out]

        for i in range(self.n_stages - 1):
            out = self.down_blocks[i].smart_forward(feature_maps[-1])
            feature_maps.append(out)

        out, att = self.temporal_encoder(
            feature_maps[-1], batch_positions=batch_positions, pad_mask=pad_mask
        )

        dec_feats = []
        for i in range(self.n_stages - 1):
            skip = self.temporal_aggregator(
                feature_maps[-(i + 2)], pad_mask=pad_mask, attn_mask=att
            )
            out = self.up_blocks[i](out, skip)
            dec_feats.append(out)

        domain_feats = {
            "input": x,
            "encoder": feature_maps,
            "decoder": dec_feats,
        }
        return out, domain_feats


class MultiUTAEFMoWCoDEx(nn.Module):
    """
    Stage 1 CoDEx model for FMoW image classification:
      - 3.1M-param MultiUTAE backbone (`in_features=224`)
      - D linear domain heads h_1..h_D applied to globally pooled features
      - Learnable D x D affinity matrix with row-wise masked softmax (excluding diagonal)
        for the cross-domain consistency loss L_con (Eq. 2).
    """

    def __init__(
        self,
        input_dim=3,
        num_domains=100,
        num_classes=62,
        in_features=224,
        seq_length=1,
        return_all_heads=False,
        str_conv_k=4,
        str_conv_s=2,
        str_conv_p=1,
        agg_mode="att_group",
        encoder_norm="group",
        n_head=16,
        d_k=4,
        pad_value=None,
        padding_mode="reflect",
        T=1000,
        offset=0,
    ):
        super().__init__()
        self.backbone = MultiUTAEFMoWBackbone(
            input_dim=input_dim,
            in_features=in_features,
            str_conv_k=str_conv_k,
            str_conv_s=str_conv_s,
            str_conv_p=str_conv_p,
            agg_mode=agg_mode,
            encoder_norm=encoder_norm,
            n_head=n_head,
            d_k=d_k,
            pad_value=pad_value,
            padding_mode=padding_mode,
            T=T,
            offset=offset,
        )
        self.num_domains = num_domains
        self.num_classes = num_classes
        self.seq_length = seq_length
        self.return_all_heads = return_all_heads

        # Linear domain expert heads h_d (Paper Sec. 3.3)
        self.out_heads = nn.ModuleList(
            [nn.Linear(self.backbone.enc_dim, num_classes) for _ in range(num_domains)]
        )
        # Learnable D x D domain affinity matrix (Paper Sec. 3.1)
        self.all_coord_weights = nn.Parameter(torch.zeros(num_domains, num_domains))

    def _get_affinity_matrix(self):
        diag_mask = torch.eye(
            self.num_domains, device=self.all_coord_weights.device, dtype=torch.bool
        )
        masked = self.all_coord_weights.masked_fill(diag_mask, float("-inf"))
        return F.softmax(masked, dim=-1)

    def forward(self, batch):
        x = batch["data"] if "data" in batch else batch["input"]
        batch_positions = batch.get("positions", None)

        out, domain_feats = self.backbone(x, batch_positions=batch_positions)
        pooled = out.mean(dim=(1, 3, 4))  # (B, C_dec)

        # (D, B, K)
        all_logits = torch.stack([head(pooled) for head in self.out_heads], dim=0)

        if self.return_all_heads:
            return {"logits": all_logits, "domain_feats": domain_feats}

        if self.training:
            domains = torch.as_tensor(batch["idx"], device=x.device, dtype=torch.long)
            batch_indices = torch.arange(pooled.shape[0], device=x.device)

            # Domain-specific prediction: phi_{d_i}(x_i) -> (B, K)
            out_logits_s = all_logits[domains, batch_indices, :]

            # Consistency prediction: sum_{e != d_i} a_{d_i, e} phi_e(x_i) -> (B, K)
            affinity = self._get_affinity_matrix()
            weights = affinity[domains]  # (B, D)
            out_logits_c = torch.einsum("bd,dbk->bk", weights, all_logits)

            return {
                "out_logits_s": out_logits_s,
                "out_logits_c": out_logits_c,
            }

        # Eval / test before Stage 2 selector: uniform expert average + all head logits for oracle
        out_logits_s = all_logits.mean(dim=0)
        return {
            "logits": all_logits,
            "out_logits_s": out_logits_s,
            "out_logits_c": None,
        }


class MultiUTAEFMoWD3G(nn.Module):
    """
    D3G baseline for FMoW image classification:
      - Same 3.1M-param MultiUTAE backbone + D linear domain heads
      - Uses geographic domain proximity weights `batch["geo_weight"]` (computed from
        sample/country GPS coordinates) for cross-domain consistency during training
        and weighted expert aggregation at test time.
    """

    def __init__(
        self,
        input_dim=3,
        num_domains=100,
        num_classes=62,
        in_features=224,
        seq_length=1,
        return_all_heads=False,
        str_conv_k=4,
        str_conv_s=2,
        str_conv_p=1,
        agg_mode="att_group",
        encoder_norm="group",
        n_head=16,
        d_k=4,
        pad_value=None,
        padding_mode="reflect",
        T=1000,
        offset=0,
    ):
        super().__init__()
        self.backbone = MultiUTAEFMoWBackbone(
            input_dim=input_dim,
            in_features=in_features,
            str_conv_k=str_conv_k,
            str_conv_s=str_conv_s,
            str_conv_p=str_conv_p,
            agg_mode=agg_mode,
            encoder_norm=encoder_norm,
            n_head=n_head,
            d_k=d_k,
            pad_value=pad_value,
            padding_mode=padding_mode,
            T=T,
            offset=offset,
        )
        self.num_domains = num_domains
        self.num_classes = num_classes
        self.seq_length = seq_length
        self.return_all_heads = return_all_heads

        self.out_heads = nn.ModuleList(
            [nn.Linear(self.backbone.enc_dim, num_classes) for _ in range(num_domains)]
        )

    def forward(self, batch):
        x = batch["data"] if "data" in batch else batch["input"]
        batch_positions = batch.get("positions", None)

        out, domain_feats = self.backbone(x, batch_positions=batch_positions)
        pooled = out.mean(dim=(1, 3, 4))  # (B, C_dec)
        all_logits = torch.stack([head(pooled) for head in self.out_heads], dim=0)  # (D, B, K)

        geo_w = batch["geo_weight"].to(device=x.device, dtype=all_logits.dtype)  # (B, D)

        if self.training:
            domains = torch.as_tensor(batch["idx"], device=x.device, dtype=torch.long)
            batch_indices = torch.arange(pooled.shape[0], device=x.device)

            out_logits_s = all_logits[domains, batch_indices, :]

            # Zero out the sample's own domain weight for cross-domain consistency
            cons_w = geo_w.clone()
            cons_w[batch_indices, domains] = 0.0
            cons_w = cons_w / (cons_w.sum(dim=-1, keepdim=True) + 1e-6)
            out_logits_c = torch.einsum("bd,dbk->bk", cons_w, all_logits)

            return {
                "out_logits_s": out_logits_s,
                "out_logits_c": out_logits_c,
            }

        eval_w = geo_w / (geo_w.sum(dim=-1, keepdim=True) + 1e-6)
        out_logits_s = torch.einsum("bd,dbk->bk", eval_w, all_logits)
        return {
            "logits": all_logits,
            "out_logits_s": out_logits_s,
            "out_logits_c": None,
        }


class FMoWHeadSelector(nn.Module):
    """
    Stage 2 CoDEx Domain Expert Selection module for FMoW classification (Paper Sec. 3.2 & 3.3):
      - Freezes the Stage 1 MultiUTAEFMoWCoDEx backbone and all D linear domain heads
      - Pools features from multiple backbone blocks and applies a linear selection head h^select
        to predict expert accuracies phi^select(x) in R^D
      - Aggregates expert logits via softmax(phi^select(x) / tau) with tau = 1.0.
    """

    def __init__(
        self,
        input_dim=3,
        num_domains=100,
        num_classes=62,
        feat_type="encoder+decoder",
        in_features=224,
        seq_length=1,
        checkpoint_path=None,
        temperature=1.0,
        str_conv_k=4,
        str_conv_s=2,
        str_conv_p=1,
        agg_mode="att_group",
        encoder_norm="group",
        n_head=16,
        d_k=4,
        pad_value=None,
        padding_mode="reflect",
        T=1000,
        offset=0,
    ):
        super().__init__()
        self.pretrained = MultiUTAEFMoWCoDEx(
            input_dim=input_dim,
            num_domains=num_domains,
            num_classes=num_classes,
            in_features=in_features,
            seq_length=seq_length,
            return_all_heads=True,
            str_conv_k=str_conv_k,
            str_conv_s=str_conv_s,
            str_conv_p=str_conv_p,
            agg_mode=agg_mode,
            encoder_norm=encoder_norm,
            n_head=n_head,
            d_k=d_k,
            pad_value=pad_value,
            padding_mode=padding_mode,
            T=T,
            offset=offset,
        )

        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
            filtered_state_dict = {
                (k[len("model."):] if k.startswith("model.") else k): v
                for k, v in state_dict.items()
            }
            self.pretrained.load_state_dict(filtered_state_dict)
            print(f"[FMoWHeadSelector] Loaded pretrained Stage 1 checkpoint: {checkpoint_path}")

        for param in self.pretrained.parameters():
            param.requires_grad = False
        self.pretrained.eval()

        self.feat_type = feat_type
        self.temperature = temperature
        self.num_domains = num_domains

        enc_widths = self.pretrained.backbone.encoder_widths
        dec_widths = self.pretrained.backbone.decoder_widths[:-1]  # outputs of up_blocks
        if feat_type == "encoder":
            concat_dim = input_dim + sum(enc_widths)
        elif feat_type == "decoder":
            concat_dim = sum(dec_widths)
        elif feat_type == "encoder+decoder":
            concat_dim = input_dim + sum(enc_widths) + sum(dec_widths)
        elif feat_type == "bottleneck":
            concat_dim = enc_widths[-1]
        else:
            raise ValueError(
                f"Unsupported feat_type `{feat_type}`. "
                "Expected one of 'encoder', 'decoder', 'encoder+decoder', 'bottleneck'."
            )

        # Paper Sec. 3.3: selection head h^select is a linear layer on multi-block pooled features
        self.selector = nn.Linear(concat_dim, num_domains)

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen Stage 1 backbone strictly in eval mode
        self.pretrained.eval()
        return self

    def _pool_features(self, domain_feats):
        pooled = []
        if self.feat_type == "bottleneck":
            pooled.append(domain_feats["encoder"][-1].mean(dim=(1, 3, 4)))
        else:
            if self.feat_type in ("encoder", "encoder+decoder"):
                pooled.append(domain_feats["input"].mean(dim=(1, 3, 4)))
                for feat in domain_feats["encoder"]:
                    pooled.append(feat.mean(dim=(1, 3, 4)))
            if self.feat_type in ("decoder", "encoder+decoder"):
                for feat in domain_feats["decoder"]:
                    pooled.append(feat.mean(dim=(1, 3, 4)))
        return torch.cat(pooled, dim=-1)

    def forward(self, batch):
        self.pretrained.eval()
        with torch.no_grad():
            out = self.pretrained(batch)
            logits_heads = out["logits"]          # (D, B, K)
            domain_feats = out["domain_feats"]

        concat_feats = self._pool_features(domain_feats)
        hs_logits = self.selector(concat_feats)   # (B, D)

        p_mix = F.softmax(hs_logits / self.temperature, dim=-1)  # (B, D)
        mixed_logits = torch.einsum("bd,dbk->bk", p_mix, logits_heads)  # (B, K)

        return {
            "logits": mixed_logits,
            "hs_logits": hs_logits,
            "logits_heads": logits_heads,
            "p_mix": p_mix,
        }
