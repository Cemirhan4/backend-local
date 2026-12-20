import base64
import io
import logging
import threading

from flask import Flask, jsonify, request

from services import ChatbotService, ImageGeneratorService

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
chatbot = ChatbotService()
painter = ImageGeneratorService()
inference_lock = threading.Lock()


@app.get("/health")
def health():
    return jsonify(status="ok", chat_model=chatbot.model_id, image_model=painter.model_id)


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    message = data.get("message")
    history = data.get("history", [])
    if not isinstance(message, str) or not message.strip() or len(message) > 2000:
        return jsonify(error="Enter a message of 1–2000 characters."), 400
    if not isinstance(history, list) or any(
        not isinstance(item, dict)
        or item.get("role") not in ("user", "assistant")
        or not isinstance(item.get("content"), str)
        or len(item["content"]) > 2000
        for item in history
    ):
        return jsonify(error="Invalid conversation history."), 400
    try:
        with inference_lock:
            reply = chatbot.reply(message.strip(), history[-6:])
        return jsonify(reply=reply, model=chatbot.model_id)
    except Exception:
        app.logger.exception("Chat inference failed")
        return jsonify(error="Chat inference failed. Check the local server log."), 500


@app.post("/api/generate-image")
def generate_image():
    data = request.get_json(silent=True)
    prompt = data.get("prompt") if isinstance(data, dict) else None
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
        return jsonify(error="Enter a prompt of 1–1000 characters."), 400
    try:
        with inference_lock:
            image = painter.generate(prompt.strip())
        output = io.BytesIO()
        image.save(output, format="PNG")
        return jsonify(
            image=base64.b64encode(output.getvalue()).decode("ascii"),
            mime_type="image/png",
            width=image.width,
            height=image.height,
            engine=painter.model_id,
        )
    except Exception:
        app.logger.exception("Image inference failed")
        return jsonify(error="Image generation failed. Check the local server log."), 500


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="0.0.0.0", port=5009, debug=False)
