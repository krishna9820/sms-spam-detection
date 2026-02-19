from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Model load karein
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        message = request.form['message']
        msg_vec = vectorizer.transform([message])
        prediction = model.predict(msg_vec)[0]
        
        if prediction == 1:
            result = "⚠️ SPAM Detected!"
        else:
            result = "✅ Not Spam (Ham)"
        
        return render_template('index.html', result=result, message=message)

if __name__ == '__main__':
    app.run(debug=True)