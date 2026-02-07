import os
import sys
modules = ['groundinggpt', 'mm_audio', 'TrajCrafter']
current_dir = os.path.dirname(os.path.abspath(__file__))
for module in modules:
    sys.path.append(os.path.join(current_dir, module))
import cv2
import json
import torch
import argparse
import re
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
import torchvision
from lego.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IMAGE_START_TOKEN, DEFAULT_IMAGE_END_TOKEN
from lego.conversation import SeparatorStyle
from lego import conversation as conversation_lib
from lego.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria, load_image_square, postprocess_output
from lego.model.builder import CONFIG, load_pretrained_model
from lego.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IMAGE_START_TOKEN, DEFAULT_IMAGE_END_TOKEN, DEFAULT_VIDEO_PATCH_TOKEN, \
                           DEFAULT_VIDEO_START_TOKEN, DEFAULT_VIDEO_END_TOKEN, DEFAULT_SOUND_PATCH_TOKEN, DEFAULT_SOUND_START_TOKEN, DEFAULT_SOUND_END_TOKEN
from filter import hampel_filter
from tqdm import tqdm
import PIL.Image
from decord import VideoReader, cpu

class VideoGroundingOutput:
    def __init__(self, grounding = [], source_positions = []):
        self.grounding = grounding
        self.source_positions = source_positions
        self.filtered_positions = None
        self.original_positions = []

    def filter(self):
        self.filtered_positions = hampel_filter(self.source_positions)
        
    def get_positions(self):
        return self.filtered_positions if self.filtered_positions else self.source_positions

def read_video_frames(video_path, process_length, stride, max_res=0, dataset="open", start_frame=0, end_frame=-1):
    if dataset == "open":
        print("==> processing video: ", video_path)
        vid = VideoReader(video_path, ctx=cpu(0))
        print("==> original video shape: ", (len(vid), *vid.get_batch([0]).shape[1:]))

        # FIXME: hard coded
        width = 1024
        height = 576

    vid = VideoReader(video_path, ctx=cpu(0), width=width, height=height)

    if end_frame == -1:
        end_frame = len(vid)
    frames_idx = list(range(start_frame, end_frame, stride))
    print(
        f"==> downsampled shape: {len(frames_idx), *vid.get_batch([0]).shape[1:]}, with stride: {stride}"
    )
    if process_length != -1 and process_length < len(frames_idx):
        frames_idx = frames_idx[:process_length]
    print(
        f"==> final processing shape: {len(frames_idx), *vid.get_batch([0]).shape[1:]}"
    )

    # 如果返回的是 torch.Tensor，则使用 .numpy() 转换
    frames = vid.get_batch(frames_idx)
    if isinstance(frames, torch.Tensor):
        frames = frames.numpy()
    else:
        frames = frames.asnumpy()
    return frames

def load_model(checkpoint_path):
    model, tokenizer, image_processor, video_transform, context_len = load_pretrained_model(checkpoint_path)
    return model, tokenizer, image_processor

def _resize_pil_image(img, long_edge_size, nearest=False):
    S = max(img.size)
    if S > long_edge_size:
        interp = PIL.Image.LANCZOS if not nearest else PIL.Image.NEAREST
    elif S <= long_edge_size:
        interp = PIL.Image.BICUBIC
    new_size = tuple(int(round(x*long_edge_size/S)) for x in img.size)
    return img.resize(new_size, interp)

def crop_img(img, size, square_ok=False, nearest=False, crop=True):
    W1, H1 = img.size
    if size == 224:
        # resize short side to 224 (then crop)
        img = _resize_pil_image(img, round(size * max(W1/H1, H1/W1)), nearest=nearest)
    else:
        # resize long side to 512
        img = _resize_pil_image(img, size, nearest=nearest)
    W, H = img.size
    cx, cy = W//2, H//2
    if size == 224:
        half = min(cx, cy)
        img = img.crop((cx-half, cy-half, cx+half, cy+half))
    else:
        halfw, halfh = ((2*cx)//16)*8, ((2*cy)//16)*8
        if not (square_ok) and W == H:
            halfh = 3*halfw/4
        if crop:
            img = img.crop((cx-halfw, cy-halfh, cx+halfw, cy+halfh))
        else: # resize
            img = img.resize((2*halfw, 2*halfh), PIL.Image.LANCZOS)
    return img

def transform_pixel(img, pixel, size, square_ok=False, nearest=False):
    W1, H1 = img.size
    x, y = pixel

    if size == 224:
        # resize short side to 224 (then crop)
        img = _resize_pil_image(img, round(size * max(W1/H1, H1/W1)), nearest=nearest)
    else:
        # resize long side to 512
        img = _resize_pil_image(img, size, nearest=nearest)
    
    W, H = img.size
    cx, cy = W // 2, H // 2

    if size == 224:
        half = min(cx, cy)
        x = (x - (W1 // 2 - half)) * (W / W1)
        y = (y - (H1 // 2 - half)) * (H / H1)
    else:
        halfw, halfh = ((2 * cx) // 16) * 8, ((2 * cy) // 16) * 8
        if not square_ok and W == H:
            halfh = 3 * halfw / 4
        x = (x - (W1 // 2 - halfw)) * (W / W1)
        y = (y - (H1 // 2 - halfh)) * (H / H1)

    return int(x), int(y)

def process_image(image, prompt, model, tokenizer, image_processor):
    '''
    image: a path to an image file or a PIL image
    '''
    image = load_image_square(image, image_processor)
    image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()
    
    conv = conversation_lib.default_conversation.copy()
    roles = conv.roles
    
    inp = DEFAULT_IMAGE_START_TOKEN + DEFAULT_IMAGE_PATCH_TOKEN * CONFIG.image_token_len + DEFAULT_IMAGE_END_TOKEN + '\n' + prompt
    conv.append_message(conv.roles[0], inp)
    conv.append_message(conv.roles[1], None)
    
    prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    keywords = [stop_str]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
    
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=True,
            temperature=0.2,
            max_new_tokens=512,
            use_cache=True,
            stopping_criteria=[stopping_criteria])
    
    outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:]).strip()
    outputs = postprocess_output(outputs, image)
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)]
    
    return outputs

def visualize_grounding_frame(frame, grounding, center_point = None, output_path=None):
    x0, y0, x1, y1 = grounding
    frame_np = np.array(frame)
    h, w, _ = frame_np.shape
    start_point = (int(x0 * w), int(y0 * h))
    end_point = (int(x1 * w), int(y1 * h))
    if center_point is None:
        center_point = (int((x0 + x1) * w / 2), int((y0 + y1) * h / 2))
    color = (0, 255, 0)
    thickness = 2
    frame = cv2.rectangle(frame, start_point, end_point, color, thickness)
    frame = cv2.circle(frame, center_point, radius=5, color=color, thickness=-1)
    if output_path:
        cv2.imwrite(output_path, frame)
    return frame, center_point

def get_video_grounding_output(frames, prompt, model, tokenizer, image_processor, filter=True):
    video_grounding_output = VideoGroundingOutput()
    frame_count = frames.shape[0]

    for frame_idx in tqdm(range(frame_count), desc="Processing frames"):
        frame = frames[frame_idx]
        # frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(frame)
        grounding_result = process_image(frame_pil, prompt, model, tokenizer, image_processor)
        match = re.search(r'\[([0-9.e-]+),\s*([0-9.e-]+),\s*([0-9.e-]+),\s*([0-9.e-]+)\]', grounding_result)
        if match:
            grounding = [float(match.group(i)) for i in range(1, 5)]
        else:
            print(f"Failed to parse grounding coordinates from output: {grounding_result}")
            grounding = [0, 0, 0, 0]
        video_grounding_output.grounding.append(grounding)

        x0, y0, x1, y1 = grounding
        h, w, _ = frame.shape
        center_point = (int((x0 + x1) * w / 2), int((y0 + y1) * h / 2))
        video_grounding_output.original_positions.append(center_point)
        video_grounding_output.source_positions.append(transform_pixel(frame_pil, center_point, 512, square_ok=True, nearest=False))

    if filter:
        video_grounding_output.original_positions = hampel_filter(video_grounding_output.original_positions)
        video_grounding_output.source_positions = hampel_filter(video_grounding_output.source_positions)

    return video_grounding_output

def visualize(frames, output_path, video_grounding_output, fps=30):
    frame_count = frames.shape[0]
    output_frames = []
    for frame_idx in range(frame_count):
        frame = frames[frame_idx]
        grounding = video_grounding_output.grounding[frame_idx]
        center_point = video_grounding_output.original_positions[frame_idx]
        frame_with_grounding, _ = visualize_grounding_frame(frame, grounding, center_point)
        output_frames.append(frame_with_grounding)
    
    tensor_data = torch.from_numpy(np.stack(output_frames)).to(torch.uint8)  # [T, H, W, C]
    
    torchvision.io.write_video(
        output_path, tensor_data, fps=fps, video_codec='h264', options={'crf': '10'}
    )

def process_video(frames,
                  prompt,
                  model,
                  tokenizer, 
                  image_processor,
                  fps=8, 
                  visualize_save_path = None):

    # Check if shape is [T, H, W, C] and dtype is uint8
    assert frames.ndim == 4 and frames.dtype == np.uint8, "Frames should be a 4D numpy array with dtype uint8"
    video_grounding_output = get_video_grounding_output(frames, prompt, model, tokenizer, image_processor)

    if visualize_save_path:
        if not visualize_save_path.endswith('.mp4'):
            visualize_save_path = os.path.join(visualize_save_path, os.path.basename(video_path).replace('.mp4', '_processed.mp4'))
        visualize(frames, visualize_save_path, video_grounding_output, fps)
        
    return video_grounding_output

def main(args):
    model, tokenizer, image_processor = load_model(args.model_path)
    frames = read_video_frames(args.video_path, process_length=args.num_frames, stride=args.stride)
    process_video(frames, args.prompt, model, tokenizer, image_processor, args.fps, args.output_video_path)

if __name__ == "__main__":
    model_path = "checkpoints/groundinggpt"
    prompt = "In this image, there is a possible sound source. Please find it and estimate its position. The only value you need to return is the position of the sound source in the form [x0, y0, x1, y1]. Do not include any text other than that. "
    # prompt with multiple sound sources
    # 
    video_path = ""
    output_video_path = ""
    
    class Args:
        def __init__(self, model_path, video_path, prompt, output_video_path):
            self.model_path = model_path
            self.video_path = video_path
            self.prompt = prompt
            self.output_video_path = output_video_path
            self.fps = 8
            self.num_frames = 16
            self.stride = 1
    
    args = Args(model_path, video_path, prompt, output_video_path)
    main(args)