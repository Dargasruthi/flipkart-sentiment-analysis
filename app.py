from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("sentiment_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

@app.route('/', methods=['GET','POST'])
def home():
    sentiment = ""
    if request.method == 'POST':
        review = request.form['review']
        review_tfidf = tfidf.transform([review])
        prediction = model.predict(review_tfidf)[0]
        sentiment = "Positive 😊" if prediction == 1 else "Negative 😠"
    return render_template('index.html', sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)
