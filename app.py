
from flask import Flask, request, jsonify
from predict_house import predict_house_price
from flask import render_template
app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        predicted_price = predict_house_price(
            bedrooms=float(data["bedrooms"]),
            bathrooms=float(data["bathrooms"]),
            sqft_living=float(data["sqft_living"]),
            sqft_lot=float(data["sqft_lot"]),
            floors=float(data["floors"]),
            waterfront=int(data["waterfront"]),
            view=int(data["view"]),
            condition=int(data["condition"]),
            grade=int(data["grade"]),
            sqft_above=float(data["sqft_above"]),
            sqft_basement=float(data["sqft_basement"]),
            yr_built=int(data["yr_built"]),
            yr_renovated=int(data["yr_renovated"]),
            zipcode=int(data["zipcode"]),
            lat=float(data["lat"]),
            long=float(data["long"]),
            sale_year=int(data["sale_year"]),
            sale_month=int(data["sale_month"]),
            sqft_living15=float(data["sqft_living15"]),
            sqft_lot15=float(data["sqft_lot15"])
        )

        return jsonify({
            "success": True,
            "predicted_price": predicted_price,
            "currency": "USD"
        })

    except (KeyError, TypeError, ValueError) as error:
        return jsonify({
            "success": False,
            "error": f"Invalid or missing input: {error}"
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "success": False,
            "error": "Prediction could not be completed."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
