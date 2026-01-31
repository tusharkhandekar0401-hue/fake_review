from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        review = request.form["review"]
        review_vec = vectorizer.transform([review])
        prediction = model.predict(review_vec)
        if prediction[0] == 1:
            result = "Fake Review ❌"
        else:
            result = "Genuine Review ✅"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
