from flask import Flask, render_template, request

from model import MODEL_PATH, predict_shopping_mode, train_and_save


app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    if not MODEL_PATH.exists():
        train_and_save()

    customer = request.form.to_dict()
    prediction, probabilities = predict_shopping_mode(customer)
    probability = probabilities.get(prediction, 0.0)
    return render_template(
        "result.html",
        prediction=prediction,
        probability=probability,
        probabilities=probabilities,
        customer=customer,
    )


if __name__ == "__main__":
    app.run(debug=True)