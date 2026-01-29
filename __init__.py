"""
ComfyUI Prompt Saver Node
Saves images with thumbnails and prompts as reference cards for easy browsing.

Installation:
1. Copy this folder to ComfyUI/custom_nodes/
2. Restart ComfyUI
3. Find "Save Image + Prompt Reference" in the image/save category
"""

from .prompt_saver_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

WEB_DIRECTORY = None
