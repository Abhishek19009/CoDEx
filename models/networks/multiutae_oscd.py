import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBlock, DownConvBlock, UpConvBlock
from .multiltae import MultiLTAE
from .multiutae_multihead_affinity import Temporal_Aggregator


class MultiUTAEOSCDBackbone(nn.Module):
    """
    Default 260K-parameter MultiUTAE backbone (`in_features=64`) for OSCD-3 ch.
    binary change detection on 2-date 75x75 RGB image pairs (Paper Sec. 3.3).
    """

    def __init__(
        self,
        input_dim=3,
        in_features=64,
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
            x: (B, 2, C, H, W)
            batch_positions: (B, 2) or None
        Returns:
            out: (B, 2, decoder_widths[0], H, W)
            domain_feats: dict with 'input', 'encoder' (list), 'decoder' (list)
        """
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


def _apply_change_head(head, out):
    """
    Apply a domain convolutional head to a 2-date feature map (B, 2, C, H, W)
    and subtract the logits of the two consecutive dates (Paper Sec. 3.3):
        z_change = z(t=1) - z(t=0)  -> shape (B, 1, num_classes, H, W)
    """
    bs, seq_len, c, h, w = out.shape
    per_date = head(out.reshape(bs * seq_len, c, h, w)).view(bs, seq_len, -1, h, w)
    diff = per_date[:, 1] - per_date[:, 0]  # (B, num_classes, H, W)
    return diff.unsqueeze(1)                # (B, 1, num_classes, H, W)


class MultiUTAEOSCDCoDEx(nn.Module):
    """
    Stage 1 CoDEx model for OSCD-3 ch. change detection:
      - 260K-param MultiUTAE backbone (`in_features=64`)
      - 14 domain-specific 3x3 convolutional heads with temporal logit subtraction
      - Learnable 14 x 14 affinity matrix with row-wise masked softmax (excluding diagonal)
        for cross-domain consistency loss L_con.
    """

    def __init__(
        self,
        input_dim=3,
        num_domains=14,
        num_classes=2,
        in_features=64,
        seq_length=2,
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
        self.backbone = MultiUTAEOSCDBackbone(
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

        self.out_convs = nn.ModuleList(
            [
                ConvBlock(
                    nkernels=[self.backbone.enc_dim, in_features // 4, num_classes],
                    padding_mode=padding_mode,
                    norm="None",
                    store_act=False,
                )
                for _ in range(num_domains)
            ]
        )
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
        # (D, B, 1, K, H, W)
        all_logits = torch.stack(
            [_apply_change_head(head, out) for head in self.out_convs], dim=0
        )

        if self.return_all_heads:
            return {"logits": all_logits, "domain_feats": domain_feats}

        if self.training:
            domains = torch.as_tensor(batch["idx"], device=x.device, dtype=torch.long)
            batch_indices = torch.arange(x.shape[0], device=x.device)

            out_logits_s = all_logits[domains, batch_indices]  # (B, 1, K, H, W)
            affinity = self._get_affinity_matrix()
            weights = affinity[domains]  # (B, D)
            out_logits_c = torch.einsum("bd,dbtkhw->btkhw", weights, all_logits)

            return {
                "out_logits_s": out_logits_s,
                "out_logits_c": out_logits_c,
            }

        out_logits_s = all_logits.mean(dim=0)
        return {
            "logits": all_logits,
            "out_logits_s": out_logits_s,
            "out_logits_c": None,
        }


class MultiUTAEOSCDD3G(nn.Module):
    """
    D3G baseline for OSCD-3 ch. change detection:
      - Same 260K-param MultiUTAE backbone + 14 logit-subtraction change heads
      - Uses geographic city proximity weights `batch["geo_weight"]` for consistency
        loss during training and weighted aggregation at test time.
    """

    def __init__(
        self,
        input_dim=3,
        num_domains=14,
        num_classes=2,
        in_features=64,
        seq_length=2,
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
        self.backbone = MultiUTAEOSCDBackbone(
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

        self.out_convs = nn.ModuleList(
            [
                ConvBlock(
                    nkernels=[self.backbone.enc_dim, in_features // 4, num_classes],
                    padding_mode=padding_mode,
                    norm="None",
                    store_act=False,
                )
                for _ in range(num_domains)
            ]
        )

    def forward(self, batch):
        x = batch["data"] if "data" in batch else batch["input"]
        batch_positions = batch.get("positions", None)

        out, domain_feats = self.backbone(x, batch_positions=batch_positions)
        all_logits = torch.stack(
            [_apply_change_head(head, out) for head in self.out_convs], dim=0
        )  # (D, B, 1, K, H, W)

        geo_w = batch["geo_weight"].to(device=x.device, dtype=all_logits.dtype)  # (B, D)

        if self.training:
            domains = torch.as_tensor(batch["idx"], device=x.device, dtype=torch.long)
            batch_indices = torch.arange(x.shape[0], device=x.device)

            out_logits_s = all_logits[domains, batch_indices]

            cons_w = geo_w.clone()
            cons_w[batch_indices, domains] = 0.0
            cons_w = cons_w / (cons_w.sum(dim=-1, keepdim=True) + 1e-6)
            out_logits_c = torch.einsum("bd,dbtkhw->btkhw", cons_w, all_logits)

            return {
                "out_logits_s": out_logits_s,
                "out_logits_c": out_logits_c,
            }

        eval_w = geo_w / (geo_w.sum(dim=-1, keepdim=True) + 1e-6)
        out_logits_s = torch.einsum("bd,dbtkhw->btkhw", eval_w, all_logits)
        return {
            "logits": all_logits,
            "out_logits_s": out_logits_s,
            "out_logits_c": None,
        }


def _make_conv_stack(in_ch, out_ch, num_convs, kernel_size, padding_mode, norm_type="batch"):
    blocks = [
        ConvBlock(
            nkernels=[in_ch, out_ch],
            k=kernel_size,
            padding_mode=padding_mode,
            norm=norm_type,
            store_act=False,
        )
    ]
    for _ in range(max(0, num_convs - 1)):
        blocks.append(
            ConvBlock(
                nkernels=[out_ch, out_ch],
                k=kernel_size,
                padding_mode=padding_mode,
                norm=norm_type,
                store_act=False,
            )
        )
    return nn.ModuleList(blocks)


class OSCDHeadSelector(nn.Module):
    """
    Stage 2 CoDEx Domain Expert Selection module for OSCD-3 ch. change detection
    (Paper Sec. 3.2 & 3.3):
      - Freezes the Stage 1 MultiUTAEOSCDCoDEx model
      - Applies 3x3 ConvBlocks dynamically to multi-scale backbone features (supporting 75x75)
      - Pools temporally and spatially, concatenates channels, and predicts expert scores
        phi^select(x) in R^14 via a linear layer
      - Aggregates change-detection head logits using softmax(phi^select(x) / tau).
    """

    def __init__(
        self,
        input_dim=3,
        num_domains=14,
        num_classes=2,
        feat_type="encoder+decoder",
        kernel_size=3,
        num_convs=1,
        out_first=16,
        in_features=64,
        seq_length=2,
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
        self.pretrained = MultiUTAEOSCDCoDEx(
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
            print(f"[OSCDHeadSelector] Loaded pretrained Stage 1 checkpoint: {checkpoint_path}")

        for param in self.pretrained.parameters():
            param.requires_grad = False
        self.pretrained.eval()

        self.feat_type = feat_type
        self.temperature = temperature
        self.num_domains = num_domains
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        enc_widths = self.pretrained.backbone.encoder_widths
        dec_widths = self.pretrained.backbone.decoder_widths[:-1]

        if feat_type == "encoder":
            self.conv_input = _make_conv_stack(input_dim, out_first, num_convs, kernel_size, padding_mode)
            self.conv_enc = nn.ModuleList(
                [_make_conv_stack(w, out_first, num_convs, kernel_size, padding_mode) for w in enc_widths]
            )
            n_blocks = 1 + len(enc_widths)
        elif feat_type == "decoder":
            self.conv_dec = nn.ModuleList(
                [_make_conv_stack(w, out_first, num_convs, kernel_size, padding_mode) for w in dec_widths]
            )
            n_blocks = len(dec_widths)
        elif feat_type == "encoder+decoder":
            self.conv_input = _make_conv_stack(input_dim, out_first, num_convs, kernel_size, padding_mode)
            self.conv_enc = nn.ModuleList(
                [_make_conv_stack(w, out_first, num_convs, kernel_size, padding_mode) for w in enc_widths]
            )
            self.conv_dec = nn.ModuleList(
                [_make_conv_stack(w, out_first, num_convs, kernel_size, padding_mode) for w in dec_widths]
            )
            n_blocks = 1 + len(enc_widths) + len(dec_widths)
        elif feat_type == "bottleneck":
            self.conv_bottleneck = _make_conv_stack(enc_widths[-1], out_first, num_convs, kernel_size, padding_mode)
            n_blocks = 1
        else:
            raise ValueError(
                f"Unsupported feat_type `{feat_type}`. "
                "Expected one of 'encoder', 'decoder', 'encoder+decoder', 'bottleneck'."
            )

        self.linear = nn.Linear(n_blocks * out_first, num_domains)

    def train(self, mode=True):
        super().train(mode)
        self.pretrained.eval()
        return self

    def _apply_and_pool(self, feat, conv_stack):
        # feat: (B, T, C, H, W)
        bs, t, c, h, w = feat.shape
        x = feat.reshape(bs * t, c, h, w)
        for conv_block in conv_stack:
            x = conv_block(x)
        x = x.view(bs, t, *x.shape[1:])
        x = x.mean(dim=1)                  # Temporal pooling -> (B, C', H, W)
        x = self.global_pool(x).view(bs, -1)  # Spatial pooling -> (B, C')
        return x

    def forward(self, batch):
        self.pretrained.eval()
        with torch.no_grad():
            out = self.pretrained(batch)
            logits_heads = out["logits"]          # (D, B, 1, K, H, W)
            domain_feats = out["domain_feats"]

        pooled_list = []
        if self.feat_type == "bottleneck":
            pooled_list.append(
                self._apply_and_pool(domain_feats["encoder"][-1], self.conv_bottleneck)
            )
        else:
            if self.feat_type in ("encoder", "encoder+decoder"):
                pooled_list.append(
                    self._apply_and_pool(domain_feats["input"], self.conv_input)
                )
                for feat, stack in zip(domain_feats["encoder"], self.conv_enc):
                    pooled_list.append(self._apply_and_pool(feat, stack))
            if self.feat_type in ("decoder", "encoder+decoder"):
                for feat, stack in zip(domain_feats["decoder"], self.conv_dec):
                    pooled_list.append(self._apply_and_pool(feat, stack))

        concat_feats = torch.cat(pooled_list, dim=-1)
        hs_logits = self.linear(concat_feats)     # (B, D)

        p_mix = F.softmax(hs_logits / self.temperature, dim=-1)  # (B, D)
        mixed_logits = torch.einsum("bd,dbtkhw->btkhw", p_mix, logits_heads)  # (B, 1, K, H, W)

        return {
            "logits": mixed_logits,
            "hs_logits": hs_logits,
            "logits_heads": logits_heads,
            "p_mix": p_mix,
        }
