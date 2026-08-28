import os

from dotenv import load_dotenv
from groq import Groq

from pandasai import SmartDataframe
from pandasai.llm.base import LLM


# ---------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------

load_dotenv()


# ---------------------------------
# CUSTOM DIRECT GROQ LLM
# ---------------------------------

class DirectGroqLLM(LLM):

    def __init__(self):

        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        self.model = "openai/gpt-oss-20b"


    # This is the method PandasAI calls
    def call(
        self,
        instruction,
        value,
        suffix=""
    ):

        # PandasAI gives us its generated prompt
        prompt = (
            str(instruction)
            + "\n"
            + str(value)
            + "\n"
            + str(suffix)
        )

        # Store the prompt for debugging
        self.last_prompt = prompt


        # DIRECT GROQ API CALL
        response = self.client.chat.completions.create(

            model=self.model,

            messages=[

                {
                    "role": "system",
                    "content": (
                        "You are an expert Python data analyst. "
                        "Follow the instructions carefully. "
                        "Generate valid Python code when requested."
                    )
                },

                {
                    "role": "user",
                    "content": prompt
                }

            ],

            temperature=0.1

        )


        # Return the response directly to PandasAI
        return response.choices[0].message.content


    @property
    def type(self):

        return "direct_groq"


# ---------------------------------
# ANALYZE DATA
# ---------------------------------

def analyze_data(df, question):


    # Create YOUR custom Groq LLM
    llm = DirectGroqLLM()


    # Give it directly to PandasAI
    pandas_ai = SmartDataframe(

        df,

        config={

            "llm": llm,

            "verbose": False,

            "conversational": False

        }

    )


    # PandasAI starts its normal workflow
    result = pandas_ai.chat(question)


    return result