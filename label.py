import base64
import json
import re 
from llm import Label
from pathlib import Path

class GenerateLabel(Label):
    def __init__(self, context_prompt_path:Path, llm_deployed_model = 'gpt-4o'):
        super().__init__(context_prompt_path, llm_deployed_model)

    def encode_image(self, image_path:Path):
        """Encodes an image to Base64 string"""
        try:
            with image_path.open('rb') as f:
                return base64.b64encode(f.read()).decode('utf-8')
        except Exception as e:
            print(f"Error encoding image {image_path}: {e}")
            return None

    def parse_json_str(self, json_str:str) -> dict:
        """Extract JSON from a string, handling edge cases"""
        try:
            match = re.search(r"```json\s*(.*?)\s*```", json_str, re.DOTALL)
            if match:
                json_data = match.group(1).strip()
            else:
                json_data = json_str.strip()

            return json.loads(json_data)
        except (json.JSONDecodeError, IndexError) as e:
            print(f"Error parsing JSON: {e}")
            return None

if __name__=='__main__':
    context_prompt = Path('prompts') / 'label.md'
    generate_label = GenerateLabel(context_prompt_path=context_prompt) # Keyword Argument

    image_path = Path('frames') / "frame_0.jpg"
    b64_image = generate_label.encode_image(image_path)
    response = generate_label.run(b64_image)
    response = generate_label.parse_json_str(response)
    print(f"{type(response)}, {response}")