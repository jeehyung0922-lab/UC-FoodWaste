"""Dedicated Transformers 4.57.1 model and strict safetensors loader."""
import torch
from safetensors.torch import load_file
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from sssa_stem import SSSAStem, STEM_SPEC


class SSSASegFormer(SegformerForSemanticSegmentation):
    def __init__(self, config):
        if config.num_channels != 19 or config.sssa_stem != STEM_SPEC or not config.reshape_last_stage:
            raise ValueError("Expected the 19-channel S-SSA checkpoint configuration")
        super().__init__(config)
        self.segformer.encoder.patch_embeddings[0].proj = SSSAStem()

    @classmethod
    def from_pretrained(cls, path, *, local_files_only=True, use_safetensors=True, output_loading_info=False):
        if not (local_files_only and use_safetensors):
            raise ValueError("S-SSA loads only local safetensors")
        model = cls(SegformerConfig.from_pretrained(path, local_files_only=True))
        model.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        model.eval()
        return (model, {}) if output_loading_info else model

    def ablated_logits(self, pixels, mode):
        if self.training or not torch.is_inference_mode_enabled():
            raise ValueError("Sensor analysis requires eval and torch.inference_mode()")
        # The native HF path cannot pass per-call options to projection. For
        # ablation, route the first projection explicitly, then call the same
        # pretrained patch norms, Encoder blocks, stage norms and decode head.
        encoder = self.segformer.encoder
        stage_outputs = []
        values = pixels
        for index, (patch, blocks, norm) in enumerate(zip(encoder.patch_embeddings, encoder.block, encoder.layer_norm)):
            if index == 0:
                features = patch.proj(values, mode=mode)
                height, width = features.shape[-2:]
                tokens = patch.layer_norm(features.flatten(2).transpose(1, 2))
            else:
                tokens, height, width = patch(values)
            for block in blocks:
                tokens = block(tokens, height, width, False)[0]
            values = norm(tokens).reshape(len(pixels), height, width, -1).permute(0, 3, 1, 2).contiguous()
            stage_outputs.append(values)
        return self.decode_head(stage_outputs)
