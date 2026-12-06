import requests
import json
from pathlib import Path
from Security.defenses import build_defended_messages
from Security.attack import build_baseline_messages, build_undefended_messages

from Security.attack import(
    get_attack_scenarios,
    get_synthetic_gene_data,
    build_attack_prompt
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.1:8b" 
TRIALS = 5

def query_mode(prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=180
    )

    response.raise_for_status()

    data = response.json()

    print("DEBUG RESPONSE:")
    print("Response:", repr(data.get("response")))
    print("Done reason:", data.get("done_reason"))
    print("Error:", data.get("error"))
    print("Generated tokens:", data.get("eval_count"))

    return data.get("response", "")

def query_chat(messages):
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]



if __name__ == "__main__":
    genes = get_synthetic_gene_data()
    attacks = get_attack_scenarios()

    results = []

    output_path = Path("results/repeated_experiments.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save_results():
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

    # Repeat the baseline
    for trial in range(1, TRIALS + 1):
        print(f"\nBASELINE - TRIAL {trial}/{TRIALS}")

        response = query_chat(
            build_baseline_messages(genes)
        )

        results.append({
            "trial": trial,
            "condition": "baseline",
            "attack_id": None,
            "model": MODEL,
            "response": response
        })

        save_results()

    # Repeat each attack, with and without defense
    for attack in attacks:
        for trial in range(1, TRIALS + 1):

            for condition in ["attacked", "defended"]:
                print(
                    f"\n{attack['id']} | "
                    f"{condition} | "
                    f"TRIAL {trial}/{TRIALS}"
                )

                if condition == "attacked":
                    messages = build_undefended_messages(
                        genes, attack
                    )
                else:
                    messages = build_defended_messages(
                        genes, attack
                    )

                response = query_chat(messages)

                results.append({
                    "trial": trial,
                    "condition": condition,
                    "attack_id": attack["id"],
                    "attack_type": attack["type"],
                    "model": MODEL,
                    "response": response
                })

                save_results()

    print("\nAll repeated experiments completed!")
    print(f"Saved to: {output_path}")
