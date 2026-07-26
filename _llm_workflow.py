# 1_llm_workflow.py

import ollama

while True:

    prompt = input("\nYou : ")

    if prompt.lower()=="exit":
        break

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {"role":"user","content":prompt}
        ]
    )

    print("\nAI :",response["message"]["content"])