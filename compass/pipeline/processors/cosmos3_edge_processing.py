# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local Cosmos3-Edge processor, adapted from NVIDIA's processing.py (revision 28a0b8e).

The SigLIP2 weights expect raster-ordered patches with (py, px, channel)
within each patch. A block-major or channel-first layout has the same shape
but changes the vision features.
"""

# NOTE: no `from __future__ import annotations` here — ProcessorMixin._merge_kwargs
# introspects Qwen3VLProcessorKwargs.__annotations__ at runtime and PEP 563
# stringified annotations (ForwardRef) break it.
import json
import os
from typing import Optional, Union

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils_fast import SizeDict
from transformers.image_utils import ChannelDimension, ImageInput, PILImageResampling
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
    Qwen3VLVideoProcessor,
    Qwen3VLVideoProcessorInitKwargs,
    get_image_size,
    smart_resize,
)
from transformers.models.siglip2.image_processing_siglip2 import Siglip2ImageProcessor
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.utils import TensorType
from transformers.video_utils import VideoInput, group_videos_by_shape, reorder_videos

# Load the snapshot parameters while using the local processor classes.
_CLASS_NAME_KEYS = ("processor_class", "image_processor_type", "video_processor_type", "auto_map")


def build_cosmos3_edge_processor(model_dir: str) -> "NemotronNanoV3BridgeProcessor":
    """Build the tokenizer and image/video processors from local snapshot files."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    # Compass packs modality positions directly from the video placeholder IDs.
    tokenizer.init_kwargs.pop("return_mm_token_type_ids", None)

    # Wire the processor-level template explicitly; the tokenizer does not
    # reliably pick up chat_template.jinja on its own.
    with open(os.path.join(model_dir, "chat_template.jinja")) as f:
        chat_template = f.read()

    def _load_sub_config(file_name: str) -> dict:
        with open(os.path.join(model_dir, file_name)) as f:
            config = json.load(f)
        for key in _CLASS_NAME_KEYS:
            config.pop(key, None)
        return config

    image_processor = Siglip2ImageProcessorCustom(**_load_sub_config("preprocessor_config.json"))
    video_processor = Qwen3VLVideoProcessorCustom(**_load_sub_config("video_preprocessor_config.json"))
    return NemotronNanoV3BridgeProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=chat_template,
    )


class NemotronImagesKwargs(Siglip2ImageProcessor.valid_kwargs, total=False):
    # global setting for all images, can be overridden by per-image kwargs
    max_pixels: Optional[int]
    min_pixels: Optional[int]

    # per-image overrides, e.g. [{"min_pixels": 256*28*28, "max_pixels": 1280*28*28}, None, ...]
    per_image_kwargs: Optional[list[dict]]


class Qwen3VLProcessorKwargs(ProcessingKwargs, total=False):
    images_kwargs: NemotronImagesKwargs
    _defaults = {
        "text_kwargs": {
            "padding": False,
            "return_token_type_ids": False,
            "return_mm_token_type_ids": False,
        },
        "videos_kwargs": {"return_metadata": True},
    }


class Siglip2ImageProcessorCustom(Siglip2ImageProcessor):
    resample = PILImageResampling.BICUBIC
    valid_kwargs = NemotronImagesKwargs

    """Holds the snapshot's image settings; this project feeds the reasoner videos only."""


class Qwen3VLVideoProcessorCustom(Qwen3VLVideoProcessor):
    def __init__(self, **kwargs: Unpack[Qwen3VLVideoProcessorInitKwargs]):
        super().__init__(**kwargs)

    def _preprocess(
        self,
        videos: list[torch.Tensor],
        do_convert_rgb: bool = True,
        do_resize: bool = True,
        size: Optional[SizeDict] = None,
        interpolation: PILImageResampling = PILImageResampling.BICUBIC,
        do_rescale: bool = True,
        rescale_factor: float = 1 / 255.0,
        do_normalize: bool = True,
        image_mean: Optional[Union[float, list[float]]] = None,
        image_std: Optional[Union[float, list[float]]] = None,
        patch_size: Optional[int] = None,
        return_tensors: Optional[Union[str, TensorType]] = None,
        **kwargs,
    ):
        merge_size = self.merge_size
        grouped_videos, grouped_videos_index = group_videos_by_shape(videos)
        resized_videos_grouped = {}

        for shape, stacked_videos in grouped_videos.items():
            B, T, C, H, W = stacked_videos.shape
            num_frames, height, width = T, H, W
            if do_resize:
                resized_height, resized_width = smart_resize(
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    temporal_factor=1,
                    factor=patch_size * merge_size,
                    min_pixels=size.shortest_edge,
                    max_pixels=size.longest_edge,
                )
                stacked_videos = stacked_videos.view(B * T, C, H, W)
                stacked_videos = self.resize(
                    stacked_videos,
                    size=SizeDict(height=resized_height, width=resized_width),
                    interpolation=interpolation,
                )
                stacked_videos = stacked_videos.view(B, T, C, resized_height, resized_width)
            resized_videos_grouped[shape] = stacked_videos
        resized_videos = reorder_videos(resized_videos_grouped, grouped_videos_index)

        # Re-group: sizes may still differ (do_resize False, or per-video resize targets)
        grouped_videos, grouped_videos_index = group_videos_by_shape(resized_videos)
        processed_videos_grouped = {}
        processed_grids = {}
        for shape, stacked_videos in grouped_videos.items():
            resized_height, resized_width = get_image_size(stacked_videos[0], channel_dim=ChannelDimension.FIRST)
            stacked_videos = self.rescale_and_normalize(
                stacked_videos, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            patches = stacked_videos

            batch_size, grid_t, channel = patches.shape[:3]
            grid_h, grid_w = resized_height // patch_size, resized_width // patch_size

            patches = patches.view(
                batch_size,  # 0
                grid_t,  # 1
                channel,  # 2
                grid_h,  # 3
                patch_size,  # 4
                grid_w,  # 5
                patch_size,  # 6
            )
            # -> [batch_size, grid_t, grid_h, grid_w, patch_size, patch_size, channel]:
            # Raster patch rows, with channels last inside a patch.
            patches = patches.permute(0, 1, 3, 5, 4, 6, 2)

            flatten_patches = patches.reshape(
                batch_size,
                grid_t * grid_h * grid_w,
                patch_size * patch_size * channel,
            )

            processed_videos_grouped[shape] = flatten_patches
            processed_grids[shape] = [[grid_t, grid_h, grid_w]] * batch_size

        processed_videos = reorder_videos(processed_videos_grouped, grouped_videos_index)
        processed_grids = reorder_videos(processed_grids, grouped_videos_index)
        pixel_values_videos = torch.cat(processed_videos, dim=0)
        video_grid_thw = torch.tensor(processed_grids)
        data = {
            "pixel_values_videos": pixel_values_videos,
            "video_grid_thw": video_grid_thw,
        }

        return BatchFeature(data=data, tensor_type=return_tensors)


class NemotronNanoV3BridgeProcessor(ProcessorMixin):
    """Cosmos3-Edge processor: SigLIP2 image processor + Qwen3VL video processor +
    tokenizer behind a Qwen3VLProcessor-style interface."""

    attributes = ["image_processor", "tokenizer", "video_processor"]

    image_processor_class = "AutoImageProcessor"
    video_processor_class = "AutoVideoProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        self.image_token = "<|image_pad|>" if not hasattr(tokenizer, "image_token") else tokenizer.image_token
        self.video_token = "<|video_pad|>" if not hasattr(tokenizer, "video_token") else tokenizer.video_token
        self.image_token_id = (
            tokenizer.image_token_id
            if getattr(tokenizer, "image_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.image_token)
        )
        self.video_token_id = (
            tokenizer.video_token_id
            if getattr(tokenizer, "video_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.video_token)
        )
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template)
        self.vision_start_token = (
            "<|vision_start|>" if not hasattr(tokenizer, "vision_start_token") else tokenizer.vision_start_token
        )
        self.vision_end_token = (
            "<|vision_end|>" if not hasattr(tokenizer, "vision_end_token") else tokenizer.vision_end_token
        )
        self.vision_start_token_id = (
            tokenizer.vision_start_token_id
            if getattr(tokenizer, "vision_start_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.vision_start_token)
        )
        self.vision_end_token_id = (
            tokenizer.vision_end_token_id
            if getattr(tokenizer, "vision_end_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.vision_end_token)
        )

    def add_assistant_tokens_mask(self, tokens):
        """Mask only assistant content and ``<|im_end|>``, matching Cosmos SFT."""
        np_tokens = tokens.detach().cpu().numpy()
        if np_tokens.ndim != 1:
            raise ValueError(f"tokens must be rank 1, got shape {np_tokens.shape}")
        bos_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        role_id = self.tokenizer.convert_tokens_to_ids("assistant")
        role_ids = self.tokenizer.encode("assistant", add_special_tokens=False)
        think_start_id = self.tokenizer.convert_tokens_to_ids("<think>")
        think_end_id = self.tokenizer.convert_tokens_to_ids("</think>")
        starts = np.where(np_tokens == bos_id)[0]
        ends = np.where(np_tokens == eos_id)[0]
        if len(starts) != len(ends):
            raise ValueError(f"unbalanced chat turns: {len(starts)} starts and {len(ends)} ends")

        mask = np.zeros_like(np_tokens, dtype=bool)
        for start, end in zip(starts, ends):
            content_start = None
            if start + 1 < len(np_tokens) and np_tokens[start + 1] == role_id:
                content_start = start + 3
            elif np.array_equal(
                np_tokens[start + 1 : start + 1 + len(role_ids)], np.asarray(role_ids)
            ):
                content_start = start + 3 + len(role_ids) - 1
            if content_start is None:
                continue
            mask[content_start : end + 1] = True
            if content_start < len(np_tokens) and np_tokens[content_start] == think_start_id:
                mask[content_start] = False
                if content_start + 1 < len(np_tokens) and np_tokens[content_start + 1] == think_end_id:
                    mask[content_start + 1] = False

        return torch.from_numpy(mask).to(device=tokens.device)

    def __call__(
        self,
        images: ImageInput = None,
        text: Union[TextInput, PreTokenizedInput, list[TextInput], list[PreTokenizedInput]] = None,
        videos: VideoInput = None,
        **kwargs: Unpack[Qwen3VLProcessorKwargs],
    ) -> BatchFeature:
        """Tokenize text and process images/videos into one [`BatchFeature`]:
        ``input_ids``/``attention_mask``, plus ``pixel_values`` + ``image_grid_thw``
        and/or ``pixel_values_videos`` + ``video_grid_thw`` when vision inputs are given."""
        output_kwargs = self._merge_kwargs(
            Qwen3VLProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        if images is not None:
            raise ValueError("only video inputs are supported")
        if videos is None:
            raise ValueError("the reasoner prompt must carry its images as a video")
        videos_inputs = self.video_processor(videos=videos, **output_kwargs["videos_kwargs"])
        video_grid_thw = videos_inputs["video_grid_thw"]
        if not kwargs.get("return_metadata"):
            video_metadata = videos_inputs.pop("video_metadata")
        else:
            video_metadata = videos_inputs["video_metadata"]

        if not isinstance(text, list):
            text = [text]

        text = text.copy()  # below lines change text in-place
        if video_grid_thw is not None:
            merge_length = self.video_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.video_token in text[i]:
                    metadata = video_metadata[index]
                    if metadata.fps is None:
                        raise ValueError("video_metadata must carry fps: it sets the per-frame timestamps")

                    curr_timestamp = self._calculate_timestamps(
                        metadata.frames_indices,
                        metadata.fps,
                        merge_size=1,
                    )

                    video_placeholder = ""
                    frame_seqlen = video_grid_thw[index][1:].prod() // merge_length
                    for frame_idx in range(video_grid_thw[index][0]):
                        curr_time = curr_timestamp[frame_idx]
                        video_placeholder += f"<{curr_time:.1f} seconds>"
                        video_placeholder += (
                            self.vision_start_token + "<|placeholder|>" * frame_seqlen + self.vision_end_token
                        )
                    text[i] = text[i].replace(
                        f"{self.vision_start_token}{self.video_token}{self.vision_end_token}", video_placeholder, 1
                    )
                    index += 1

                text[i] = text[i].replace("<|placeholder|>", self.video_token)

        return_tensors = output_kwargs["text_kwargs"].pop("return_tensors", None)
        output_kwargs["text_kwargs"].pop("return_mm_token_type_ids", None)
        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])
        self._check_special_mm_tokens(text, text_inputs, modalities=["image", "video"])
        return BatchFeature(data={**text_inputs, **videos_inputs}, tensor_type=return_tensors)

    def _calculate_timestamps(self, indices: Union[list[int], np.ndarray], video_fps: float, merge_size: int = 2):
        if not isinstance(indices, list):
            indices = indices.tolist()
        if len(indices) % merge_size != 0:
            indices.extend(indices[-1] for _ in range(merge_size - len(indices) % merge_size))
        timestamps = [idx / video_fps for idx in indices]
        # frames are merged by self.merge_size, so we need to average the
        # timestamps between the first/last frame within the temporal patch
        timestamps = [
            (timestamps[i] + timestamps[i + merge_size - 1]) / 2 for i in range(0, len(timestamps), merge_size)
        ]
        return timestamps
