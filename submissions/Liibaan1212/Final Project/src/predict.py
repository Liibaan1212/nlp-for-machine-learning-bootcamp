"""Load the saved winning pipeline and classify user-written messages."""
import joblib

EXAMPLES = [
    "Hi, are we still meeting for lunch tomorrow?",
    "URGENT! You have won a cash prize. Call now to claim your reward!",
    "Please send me the notes from today's lecture when you have time."
]


def main():
    bundle = joblib.load("models/best_model.joblib")
    model = bundle["model"]
    print(f"Loaded model: {bundle['model_name']}")
    for text in EXAMPLES:
        prediction = model.predict([text])[0]
        print(f"Text: {text}\\nPrediction: {prediction}\\n")


if __name__ == "__main__":
    main()
