
const form = document.getElementById("prediction-form");

form.addEventListener("submit", async function (event) {
    event.preventDefault();

    const fields = [
        "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
        "floors", "waterfront", "view", "condition", "grade",
        "sqft_above", "sqft_basement", "yr_built", "yr_renovated",
        "zipcode", "lat", "long", "sqft_living15", "sqft_lot15"
    ];

    const houseData = {};

    fields.forEach(function (field) {
        houseData[field] = Number(document.getElementById(field).value);
    });

    // Historical demonstration date: May 2015
    houseData.sale_year = 2015;
    houseData.sale_month = 5;

    const result = document.getElementById("result");
    result.textContent = "Predicting...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(houseData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        result.textContent =
            "Estimated Historical Price: $" +
            data.predicted_price.toLocaleString("en-US");

    } catch (error) {
        result.textContent = "Error: " + error.message;
    }
});
