from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("linear tcs.pkl")


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        close = float(request.form["close"])
        open_price = float(request.form["open"])
        high = float(request.form["high"])
        low = float(request.form["low"])
        volume = float(request.form["volume"])

        # Model was trained using Open, High and Low
        data = pd.DataFrame(
            [[open_price, high, low]],
            columns=["Open", "High", "Low"]
        )

        prediction = model.predict(data)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)