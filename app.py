import os
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    api_key = os.environ.get("groq_api_key","") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        return jsonify({"error": "Missing groq_api_key environment variable."}), 500

    data = request.get_json(silent=True) or {}
    messages = data.get("messages", [])
    if not messages:
        return jsonify({"error": "No messages provided."}), 400

    client = Groq(api_key=api_key)

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a helpful, friendly AI assistant."},
                    *messages,
                ],
                stream=True,
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    sse_lines = "".join(f"data:{line}\n" for line in token.split("\n"))
                    yield f"{sse_lines}\n"
        except Exception as exc:
            yield f"data:[Error: {str(exc)}]\n\n"
        finally:
            yield "data: [done]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("port") or os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)