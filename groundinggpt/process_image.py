import os
import cv2
import json
import torch
import argparse
from matplotlib import pyplot as plt
from lego.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IMAGE_START_TOKEN, DEFAULT_IMAGE_END_TOKEN
from lego.conversation import SeparatorStyle
from lego import conversation as conversation_lib
from lego.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria, load_image_square, postprocess_output
from lego.model.builder import CONFIG, load_pretrained_model
import re
from lego.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IMAGE_START_TOKEN, DEFAULT_IMAGE_END_TOKEN, DEFAULT_VIDEO_PATCH_TOKEN, \
                           DEFAULT_VIDEO_START_TOKEN, DEFAULT_VIDEO_END_TOKEN, DEFAULT_SOUND_PATCH_TOKEN, DEFAULT_SOUND_START_TOKEN, DEFAULT_SOUND_END_TOKEN


def load_model(model_path):
    model, tokenizer, image_processor, video_transform, context_len = load_pretrained_model(model_path)
    return model, tokenizer, image_processor

def process_image(image_path, prompt, model, tokenizer, image_processor):
    image = load_image_square(image_path, image_processor)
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
    outputs = postprocess_output(outputs, image_path)
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)]
    
    return outputs

def visualize_grounding(image_path, grounding, output_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image from {image_path}")
    
    x0, y0, x1, y1 = grounding
    h, w, _ = image.shape
    start_point = (int(x0 * w), int(y0 * h))
    end_point = (int(x1 * w), int(y1 * h))
    color = (0, 255, 0)  # 绿色
    thickness = 2
    image = cv2.rectangle(image, start_point, end_point, color, thickness)
    cv2.imwrite(output_path, image)

def process_images(image_folder, prompt, model, tokenizer, image_processor, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    for image_name in os.listdir(image_folder):
        image_path = os.path.join(image_folder, image_name)
        try:
            output = process_image(image_path, prompt, model, tokenizer, image_processor)
            match = re.search(r'\[([0-9.e-]+),\s*([0-9.e-]+),\s*([0-9.e-]+),\s*([0-9.e-]+)\]', output)
            if match:
                grounding = [float(match.group(i)) for i in range(1, 5)]
                output_path = os.path.join(output_folder, image_name)
                visualize_path = image_path.replace("figs", "gt").replace("frame", "grounding")
                visualize_grounding(visualize_path, grounding, output_path)
                print(f"Processed and saved result for {image_name}")
            else:
                print(f"Failed to parse grounding coordinates from output: {output}")
                grounding = None
                continue
        except Exception as e:
            print(f"Failed to process {image_name}: {e}")

def main(args):
    model, tokenizer, image_processor = load_model(args.model_path)
    process_images(args.image_folder, args.prompt, model, tokenizer, image_processor, args.output_folder)

if __name__ == "__main__":
    class Args:
        model_path = "ckpt/GroundingGPT"
        image_folder = "result/figs"
        prompt = "In this image, there is a possible sound source. Please find it and estimate its position. The only value you need to return is the position of the sound source in the form [x0, y0, x1, y1]. Do not include any text other than that. "
        output_folder = "result/gpt"
    
    args = Args()
    main(args)