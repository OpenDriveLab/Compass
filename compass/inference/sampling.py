"""Joint video/action flow sampling, with a static condition cache per CFG branch."""

import numpy as np
import torch
from diffusers import UniPCMultistepScheduler

from Compass.compass.inference.cache import reason, rope
from Compass.compass.pipeline.packing import SequencePlan, pack_va
from Compass.compass.pipeline.processors import und_merge_size, video_pad_id
from Compass.configs.data import DataConfig


class Branch:
    """One conditional or unconditional branch of classifier-free guidance."""

    def __init__(self, net, processor, encoded, features, video, action, graphs, slot='cond'):
        self.net = net
        model = net.language_model.model
        tok = processor.tokenizer
        special = {'eos_token_id': tok.eos_token_id,
                   'start_of_generation': tok.convert_tokens_to_ids('<|vision_start|>')}
        self.ids = encoded['input_ids'].tolist()
        p = self.packed = pack_va(
            [SequencePlan(encoded['n_pad'])], [self.ids], [(encoded['pixel_values'], encoded['grid_thw'])],
            [video], [action], [torch.tensor(DataConfig.domain_id)], [torch.tensor(3)],
            torch.zeros(1), [4.0], special, video_pad_id(processor), und_merge_size(processor),
        )
        self.start = p.split_lens[0]
        self.positions = p.position_ids[:, :self.start]
        p.to_cuda()
        self.seq = features.new_empty((p.sequence_length, net.hidden_size))
        self.seq[p.text_indexes] = model.embed_tokens(p.text_ids)
        self.seq[p.und_vision.sequence_indexes] = features
        _, self.cache = reason(model, self.seq[:self.start], p.position_ids[:, :self.start])
        rotation = rope(model, p.position_ids[:, self.start:], self.seq.dtype)
        self.graph = graphs.prepare(slot, self.cache, rotation)

    def velocity(self, video, action, timestep):
        p, net = self.packed, self.net
        for modality, tokens in ((p.vision, video), (p.action, action)):
            modality.tokens = [tokens.to(self.seq.dtype)]
            modality.timesteps.fill_(timestep)
        net._encode_vision(p.vision, p, self.seq)
        net._encode_action(p.action, p, self.seq)
        x = self.seq[self.start:]
        x.copy_(self.graph.denoise(x))
        dv = net._unpatchify(net.llm2vae(self.seq[p.vision.mse_loss_indexes]), p.vision)[0]
        da = net._decode_action(p.action, self.seq)[0]
        return torch.cat((dv.flatten(), da[:, :3].flatten()))


def sample(cond, uncond, video, action, guidance):
    """Run 20 UniPC steps with the same noise schedule for video and actions."""
    scheduler = UniPCMultistepScheduler(prediction_type='flow_prediction', use_flow_sigmas=True, flow_shift=3.0)
    scheduler.set_timesteps(sigmas=np.linspace(0.999, 0, 21)[:-1])
    x = torch.cat((video.flatten(), action[:, :3].flatten()))[None]
    current = video[:, :, :1].clone()
    for t in scheduler.timesteps:
        video = x[0, :video.numel()].view_as(video).clone()
        video[:, :, :1] = current
        action[:, :3] = x[0, video.numel():].view(-1, 3)
        velocity = cond.velocity(video, action, t.item())
        if uncond is not None:
            null = uncond.velocity(video, action, t.item())
            velocity = null + guidance * (velocity - null)
        x = scheduler.step(velocity[None], t, x).prev_sample
    predicted = x[0, :video.numel()].view_as(video)
    predicted[:, :, :1] = current
    return predicted, x[0, video.numel():].view(-1, 3).cpu()
