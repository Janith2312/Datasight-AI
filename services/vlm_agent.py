import os
import base64
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq


# ---------------------------------
# LOAD .ENV FROM PROJECT ROOT
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


# ---------------------------------
# GET API KEY
# ---------------------------------

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY"
)


if not GROQ_API_KEY:

    raise ValueError(
        "GROQ_API_KEY was not found. "
        "Make sure your .env file is in "
        "the MINI-PROJ folder."
    )


# ---------------------------------
# CREATE GROQ CLIENT
# ---------------------------------

client = Groq(
    api_key=GROQ_API_KEY
)


# ---------------------------------
# ANALYZE IMAGE
# ---------------------------------

def analyze_image(
    image_bytes,
    image_type,
    question
):

    base64_image = (
        base64
        .b64encode(image_bytes)
        .decode("utf-8")
    )


    image_url = (
        f"data:{image_type};base64,"
        f"{base64_image}"
    )


    response = client.chat.completions.create(

        model="qwen/qwen3.6-27b",

        messages=[

            {
                "role": "system",
                "content": (
                    "You are an expert visual "
                    "data analyst. Analyze charts, "
                    "graphs, tables, screenshots "
                    "and images carefully."
                )
            },

            {
                "role": "user",
                "content": [

                    {
                        "type": "text",
                        "text": question
                    },

                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    }

                ]
            }

        ],

        temperature=0.2,

        max_tokens=1024
    )


    return (
        response
        .choices[0]
        .message
        .content
    )