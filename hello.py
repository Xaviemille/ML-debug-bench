from dotenv import load_dotenv
import anthropic

load_dotenv()                    # reads .env and puts ANTHROPIC_API_KEY into the environment
client = anthropic.Anthropic()   # picks up the key from the environment automatically

response = client.messages.create(
    model="claude-haiku-5-5",   
    max_tokens=100,             
    messages=[
        {"role": "user", "content": "In one sentence, what is a Docker container?"}
    ],
)

print(response.content[0].text)  # the model's reply
print(response.usage)            # how many input and output tokens this call used