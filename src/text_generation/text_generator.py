from transformers import pipeline


generator = pipeline("text-generation", model="gpt2")

def generate_text(emotion):
    prompts = {
        "Triste": "Raconte une blague courte et drôle pour remonter le moral :",
        "Colère": "Raconte une histoire calme et apaisante :",
        "Heureux": "Écris un message positif et motivant :",
        "Neutre": "Dis quelque chose de gentil :"
    }

    prompt = prompts.get(emotion, "Dis quelque chose de bienveillant :")

    result = generator(
        prompt,
        max_length=50,
        num_return_sequences=1
    )

    return result[0]["generated_text"]
