import logging

import torch
from diffusers import AutoPipelineForText2Image
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class ChatbotService:
    model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"

    def __init__(self):
        self.tokenizer = None
        self.model = None

    def load(self):
        if self.model is None:
            logger.info("Loading %s on CPU", self.model_id)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=torch.float32
            ).eval()

    def reply(self, message, history):
        self.load()
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Digi Studio, a friendly digital artist inspired by "
                    "Vincent van Gogh. Help users create art. When asked for an "
                    "image prompt, reply with one vivid English text-to-image "
                    "prompt in fewer than 30 words."
                ),
            },
            *history,
            {"role": "user", "content": message},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        with torch.inference_mode():
            result = self.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        tokens = result[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()


class ImageGeneratorService:
    model_id = "stabilityai/sd-turbo"

    def __init__(self):
        self.pipeline = None

    def load(self):
        if self.pipeline is None:
            cuda = torch.cuda.is_available()
            logger.info("Loading %s (%s)", self.model_id, "CUDA" if cuda else "CPU")
            # GTX 16-series can produce NaNs during half-precision diffusion.
            options = {"torch_dtype": torch.float32}
            if cuda:
                options["variant"] = "fp16"
            pipeline = AutoPipelineForText2Image.from_pretrained(self.model_id, **options)
            if cuda:
                pipeline.enable_sequential_cpu_offload()
            pipeline.enable_attention_slicing()
            self.pipeline = pipeline

    def generate(self, prompt):
        self.load()
        with torch.inference_mode():
            image = self.pipeline(
                prompt=prompt,
                width=512,
                height=512,
                num_inference_steps=2,
                guidance_scale=0.0,
            ).images[0]
        if all(low == high for low, high in image.getextrema()):
            raise RuntimeError("Diffusion returned a uniform image.")
        return image
