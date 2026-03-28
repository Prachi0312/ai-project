from pypdf import PdfReader
import ollama

print("📄 Loading PDF...")

reader = PdfReader("sample.pdf")
text = ""

for page in reader.pages:
    content = page.extract_text()
    if content:
        text += content

print("✅ Ready! Ask questions (type 'exit' to quit)\n")

while True:
    q = input("You: ")

    if q.lower() == "exit":
        break

    res = ollama.chat(
        model="llama3",
        messages=[
            {"role": "system", "content": text},
            {"role": "user", "content": q}
        ]
    )

    print("\nAI:", res["message"]["content"], "\n")