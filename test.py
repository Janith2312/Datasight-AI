from services.groq_service import ask_groq


response = ask_groq(
    "Say hello in one sentence."
)

print(response)