import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
import folder_paths

class PromptSaverNode:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "filename_prefix": ("STRING", {"default": "prompt_ref"}),
                "thumbnail_size": ("INT", {"default": 512, "min": 128, "max": 1024, "step": 64}),
                "save_full_image": ("BOOLEAN", {"default": True}),
                "save_reference_card": ("BOOLEAN", {"default": True}),
                "save_json": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "extra_metadata": ("STRING", {"multiline": True, "default": ""}),
            }
        }
    
    RETURN_TYPES = ("IMAGE", "STRING",)
    RETURN_NAMES = ("images", "saved_path",)
    FUNCTION = "save_with_prompt"
    OUTPUT_NODE = True
    CATEGORY = "image/save"

    def clean_prompt(self, prompt_str):
        if not prompt_str:
            return "", False

        text = prompt_str.strip()

        # Strip outer quotes if present
        if text.startswith('"') and text.endswith('"') and len(text) > 2:
            text = text[1:-1]

        # Unescape: \n -> newline, \" -> quote, \\ -> backslash
        if '\\n' in text or '\\"' in text or '\\\\' in text:
            text = text.replace('\\n', '\n').replace('\\"', '"').replace('\\\\', '\\')

        # Try to parse as JSON
        if text.startswith('{') or text.startswith('['):
            try:
                return json.loads(text), True
            except:
                pass

        return text, False

    def save_with_prompt(self, images, prompt, filename_prefix, thumbnail_size, 
                         save_full_image, save_reference_card, save_json,
                         negative_prompt="", extra_metadata=""):
        
        results = []
        saved_paths = []
        
        subfolder = "prompt_references"
        full_output_folder = os.path.join(self.output_dir, subfolder)
        os.makedirs(full_output_folder, exist_ok=True)
        
        cleaned_prompt, prompt_is_json = self.clean_prompt(prompt)
        cleaned_negative, neg_is_json = self.clean_prompt(negative_prompt)
        cleaned_extra, extra_is_json = self.clean_prompt(extra_metadata)
        
        for batch_idx, image in enumerate(images):
            i = 255. * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"{filename_prefix}_{timestamp}_{batch_idx:03d}"
            
            if save_full_image:
                full_path = os.path.join(full_output_folder, f"{base_filename}_full.png")
                img.save(full_path, compress_level=4)
                saved_paths.append(full_path)
            
            if save_reference_card:
                ref_card = self.create_reference_card(img, cleaned_prompt, prompt_is_json,
                                                       cleaned_negative, thumbnail_size, cleaned_extra)
                ref_path = os.path.join(full_output_folder, f"{base_filename}_ref.png")
                ref_card.save(ref_path, compress_level=4)
                saved_paths.append(ref_path)
            
            if save_json:
                json_path = os.path.join(full_output_folder, f"{base_filename}.json")
                metadata = {
                    "prompt": cleaned_prompt,
                    "timestamp": timestamp,
                    "original_size": {"width": img.width, "height": img.height},
                    "thumbnail_size": thumbnail_size
                }
                if cleaned_negative:
                    metadata["negative_prompt"] = cleaned_negative
                if cleaned_extra:
                    metadata["extra_metadata"] = cleaned_extra
                
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2, ensure_ascii=False)
                saved_paths.append(json_path)
            
            results.append({
                "filename": f"{base_filename}_ref.png" if save_reference_card else f"{base_filename}_full.png",
                "subfolder": subfolder,
                "type": self.type
            })
        
        return {"ui": {"images": results}, "result": (images, ", ".join(saved_paths))}
    
    def format_prompt_for_display(self, prompt_data, is_json):
        if not prompt_data:
            return ""

        # Return raw JSON with indentation, exactly as sent to the LLM
        if is_json and isinstance(prompt_data, (dict, list)):
            return json.dumps(prompt_data, indent=2, ensure_ascii=False)

        return str(prompt_data)
    
    def create_reference_card(self, img, prompt_data, prompt_is_json, negative_prompt, thumbnail_size, extra_metadata):
        thumb = img.copy()
        thumb.thumbnail((thumbnail_size, thumbnail_size), Image.Resampling.LANCZOS)

        display_prompt = self.format_prompt_for_display(prompt_data, prompt_is_json)

        text_width = 700
        padding = 20
        card_width = thumb.width + text_width + (padding * 3)
        card_height = max(thumb.height + (padding * 2), 500)
        available_height = card_height - (padding * 2)

        card = Image.new('RGB', (card_width, card_height), color=(25, 25, 28))
        thumb_y = (card_height - thumb.height) // 2
        card.paste(thumb, (padding, thumb_y))

        draw = ImageDraw.Draw(card)

        # Find font path
        font_path = None
        for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                     "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
            if os.path.exists(path):
                font_path = path
                break

        if not display_prompt:
            return card

        lines = display_prompt.split('\n')
        text_x = thumb.width + (padding * 2)
        max_text_width = text_width - padding

        # Find optimal font size to fit all lines in available height
        for font_size in range(24, 6, -1):
            try:
                if font_path:
                    test_font = ImageFont.truetype(font_path, font_size)
                else:
                    test_font = ImageFont.load_default()
                    break
            except:
                test_font = ImageFont.load_default()
                break

            # Calculate total height with this font
            line_height = font_size + 4
            total_lines = 0
            for line in lines:
                wrapped = self.wrap_text(line, test_font, max_text_width, draw)
                total_lines += max(len(wrapped), 1)

            total_height = total_lines * line_height
            if total_height <= available_height:
                break

        # Use the found font size
        if font_path:
            font = ImageFont.truetype(font_path, font_size)
        else:
            font = ImageFont.load_default()

        line_height = font_size + 4
        text_y = padding

        # JSON syntax highlighting colors
        color_brace = (200, 200, 200)      # { }
        color_key = (130, 170, 255)        # "key":
        color_string = (180, 230, 150)     # "value"
        color_default = (220, 220, 220)

        for line in lines:
            wrapped = self.wrap_text(line, font, max_text_width, draw)
            if not wrapped:
                wrapped = [line]
            for wline in wrapped:
                if text_y > card_height - padding:
                    break
                # Simple syntax highlighting
                stripped = wline.strip()
                if stripped in ['{', '}', '[', ']', '},', '],']:
                    color = color_brace
                elif '":' in wline:
                    color = color_key
                elif stripped.startswith('"') and (stripped.endswith('"') or stripped.endswith('",')):
                    color = color_string
                else:
                    color = color_default

                draw.text((text_x, text_y), wline, fill=color, font=font)
                text_y += line_height

        return card
    
    def wrap_text(self, text, font, max_width, draw):
        if not text:
            return []
        words = str(text).replace('\n', ' ').split(' ')
        lines = []
        current_line = ""
        
        for word in words:
            test_line = f"{current_line} {word}".strip()
            bbox = draw.textbbox((0, 0), test_line, font=font)
            width = bbox[2] - bbox[0]
            
            if width <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        
        if current_line:
            lines.append(current_line)
        
        return lines


NODE_CLASS_MAPPINGS = {
    "PromptSaverNode": PromptSaverNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptSaverNode": "Save Image + Prompt Reference"
}
