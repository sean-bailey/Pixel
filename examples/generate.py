import argparse

import torch

from pixel import PixelForCausalLM, encode_image, register_auto_classes


def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained Pixel checkpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max_new_pixels", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--trim_padding", action="store_true")
    parser.add_argument("--image", default=None,
                        help="optional image path; requires a use_vision checkpoint")
    parser.add_argument("--chat", action="store_true",
                        help="treat --prompt as a JSON list of {role, content} messages "
                             "and render it through the checkpoint chat template")
    args = parser.parse_args()

    register_auto_classes()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PixelForCausalLM.from_pretrained(args.model).to(device)
    images = None
    if args.image:
        from PIL import Image

        images = encode_image(Image.open(args.image),
                              image_size=model.config.image_size)
        images = images.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, 3, H, W]
    prompt = args.prompt
    if args.chat:
        import json

        prompt = model.format_chat(json.loads(args.prompt), images=images)
    text = model.generate_text(
        prompt,
        max_new_pixels=args.max_new_pixels,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=not args.greedy,
        trim_padding=args.trim_padding,
        images=images,
    )
    print(text)


if __name__ == "__main__":
    main()
