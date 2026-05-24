from flask import Flask, render_template, url_for, request, flash, redirect, jsonify, send_file
import psycopg2
from dotenv import load_dotenv
import os
import requests

from werkzeug.utils import secure_filename
import tempfile
import json

load_dotenv("../.env")
connection = psycopg2.connect(
    host = os.getenv("POSTGRES_HOST"),
    password = os.getenv("POSTGRES_PASSWORD"),
    database = os.getenv("POSTGRES_DB"),
    user = os.getenv("POSTGRES_USER"),
    port = os.getenv("POSTGRES_PORT")
)
cur = connection.cursor()

app = Flask(__name__)

MODEL_URL = "http://model:8000/predict"
app.secret_key = os.getenv("SECRET_KEY")


@app.errorhandler(404)
def error_404(error):
    return render_template("error_404.html"), 404


@app.route("/")
def main():
    return render_template("main.html")

@app.route("/feedback", methods=["POST", "GET"])
def feedback():
    if request.method == "POST":
        try:
            cur.execute('INSERT INTO feedback (name, email, message) VALUES (%s, %s, %s)', (request.form['name'],request.form['email'], request.form['message']))
            connection.commit()
            flash('Сообщение успешно отправлено!' , category='success')
            return redirect(url_for('feedback'))
        except:
            connection.rollback()
            flash('Ошибка! Сообщение не отправлено', category='error')

    return render_template("feedback.html")


@app.route("/upload", methods=["POST"])
def upload():
    """Загрузка фото и отправка в модель"""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "Нет файла"}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "Файл не выбран"}), 400
        
        # Отправляем в модель сервис
        response = requests.post(
            MODEL_URL,
            files={'image': (file.filename, file.stream, file.content_type)}
        )
        
        # Возвращаем ответ от модели
        return jsonify(response.json()), response.status_code
        
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "Модель сервис не запущен. Запустите model_service.py на порту 8000"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/result_image/<path:filename>")
def serve_result_image(filename):
    """Отдача изображения с результатами"""
    return send_file(filename, mimetype='image/png')

@app.route("/result_report/<path:filepath>")
def serve_result_report(filepath):
    """Отдача текстового отчета"""
    return send_file(filepath, mimetype='text/plain', as_attachment=True)



if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)

