from flask import Flask, render_template, request, jsonify
import cv2
import dlib
import numpy as np
import json
import base64
import os
import mysql.connector
from dotenv import load_dotenv
from datetime import datetime

app = Flask(__name__)
load_dotenv()

# Initialize face detection models
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('lib/shape_predictor_68_face_landmarks.dat')
face_reco_model = dlib.face_recognition_model_v1("lib/dlib_face_recognition_resnet_model_v1.dat")

# Function to extract 128-dimension face features
def return_128d_features(img_rd):
    try:
        faces = detector(img_rd, 1)
        if len(faces) != 0:
            shape = predictor(img_rd, faces[0])
            face_descriptor = face_reco_model.compute_face_descriptor(img_rd, shape)
            # Convert dlib.vector to string
            face_descriptor_str = ','.join(map(str, face_descriptor))
            return face_descriptor_str
        else:
            return None
    except Exception as e:
        print("Error extracting face features:", e)
        return None

# Function to calculate Euclidean distance between two feature sets
def euclidean_distance(features1, features2):
    if len(features1) != len(features2):
        return "Feature sets have different dimensions"

    sum_sq_diff = 0
    n = len(features1)

    for i in range(n):
        sum_sq_diff += (features1[i] - features2[i]) ** 2

    return sum_sq_diff ** 0.5

# Function to connect to the database
def connect_to_database():
    try:
        # Retrieve credentials from environment variables
        db_host = os.environ.get('DB_HOST')
        db_user = os.environ.get('DB_USER')
        db_password = os.environ.get('DB_PASSWORD')
        db_name = os.environ.get('DB_NAME')

        connection = mysql.connector.connect(
            host=db_host,
            user=db_user,
            password=db_password,
            database=db_name
        )
        return connection
    except mysql.connector.Error as err:
        print("Error connecting to database:", err)
        return None

# Route for the homepage
@app.route('/')
def index():
    return render_template('index.html')

# Route for capturing and submitting the image
@app.route('/face_register', methods=['POST'])
def submit():
    try:
        data = request.get_json()
        if 'image' in data:
            now = datetime.now()
            formatted_now = now.strftime("%Y-%m-%d %H:%M:%S")
            print("Formatted date and time when request comming face data :", formatted_now)
            # Convert base64 image data to OpenCV format
            img_data = data['image'].split(',')[1]
            nparr = np.frombuffer(base64.b64decode(img_data), np.uint8)
            img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            # Perform feature extraction
            submitted_features = return_128d_features(img_np)
           
            if submitted_features:
                # Save features to database
                connection = connect_to_database()
                if connection:
                    cursor = connection.cursor()
                    now2 = datetime.now()
                    formatted_now2 = now2.strftime("%Y-%m-%d %H:%M:%S")
                    print("Formatted date and time when query start :", formatted_now2)
                    # Check if the submitted feature matches any existing user's feature
                    cursor.execute("SELECT vFullName, tFaceFeature FROM user_details LEFT JOIN user_master ON user_master.iUserId=user_details.iUserId WHERE user_master.iRecDeleted <> 1 AND tFaceFeature IS NOT NULL AND tFaceFeature != ''")
                    users_data = cursor.fetchall()
                    now3 = datetime.now()
                    formatted_now3 = now3.strftime("%Y-%m-%d %H:%M:%S")
                    print("Formatted date and time when query end :", formatted_now3)
                    for vFullName, user_features_str in users_data:
                        user_features = [float(x) for x in user_features_str.split(',')]
                        submitted_features_new = [float(x) for x in submitted_features.split(',')]
                        distance = euclidean_distance(submitted_features_new, user_features)
                        print("Distance =",distance," for user_id ",data['user_id']);
                        if distance < 0.4:  # Set your threshold for matching
                            cursor.close()
                            connection.close()
                            return jsonify({'status': 'fail', 'message': 'Face data already exists for user with ' + vFullName})
                    # If no match found, update the face feature for the specified user ID
                    user_id = data['user_id']
                    if user_id:
                        
                        cursor.execute("UPDATE user_details SET tFaceFeature = %s WHERE iUserId = %s", (submitted_features, user_id))
                        connection.commit()
                        cursor.close()
                        connection.close()
                        now1 = datetime.now()
                        formatted_now1 = now1.strftime("%Y-%m-%d %H:%M:%S")
                        print("Formatted date and time when response :", formatted_now1)
                        return jsonify({'status': 'success','user_id':format(user_id) , 'message': 'Face registered successfully.'})
                    else:
                        return jsonify({'status': 'fail', 'message': 'User ID not provided in the request.'})
                else:
                    return jsonify({'status': 'fail', 'message': 'Failed to connect to database.'})
            else:
                return jsonify({'status': 'fail', 'message': 'No face detected in the captured image.'})
        else:
            return jsonify({'status': 'fail', 'message': 'Image data not provided.'})
    except Exception as e:
        print("Error processing image submission:", e)
        return jsonify({'status': 'fail', 'message': 'An error occurred while processing the request.'})


@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    try:
        data = request.get_json()
        if 'image' in data:
            # print(data);
            now = datetime.now()
            formatted_now = now.strftime("%Y-%m-%d %H:%M:%S")
            print("Formatted date and time when request comming mark attendance :", formatted_now)
            # Convert base64 image data to OpenCV format
            img_data = data['image'].split(',')[1]
            user_id = data['user_id']
            nparr = np.frombuffer(base64.b64decode(img_data), np.uint8)
            img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            # Perform feature extraction
            submitted_features = return_128d_features(img_np)
           
            if submitted_features:
                # Connect to database
                connection = connect_to_database()
                if connection:
                    cursor = connection.cursor()
                    now2 = datetime.now()
                    formatted_now2 = now2.strftime("%Y-%m-%d %H:%M:%S")
                    print("Formatted date and time when query start :", formatted_now2)
                    # Retrieve all user data with non-null face features
                    cursor.execute("SELECT iUserId, tFaceFeature FROM user_details WHERE tFaceFeature IS NOT NULL AND tFaceFeature != '' AND iUserId =" + str(user_id))
                    users_data = cursor.fetchall()
                    now3 = datetime.now()
                    formatted_now3 = now3.strftime("%Y-%m-%d %H:%M:%S")
                    print("Formatted date and time when query end :", formatted_now3)
                    if not len(users_data):
                        return jsonify({'status': 'fail', 'message': 'No user found'})
                    
                    for user_id, user_features_str in users_data:
                        user_features = [float(x) for x in user_features_str.split(',')]
                        submitted_features_new = [float(x) for x in submitted_features.split(',')]
                        distance = euclidean_distance(submitted_features_new, user_features)
                        print("Distance =",distance," for user_id ",user_id);
                        if distance < 0.6:  # Set your threshold for matching
                            cursor.close()
                            connection.close()
                            now1 = datetime.now()
                            formatted_now1 = now1.strftime("%Y-%m-%d %H:%M:%S")
                            print("Formatted date and time when response :", formatted_now1)
                            return jsonify({'status': 'success', 'user_id': user_id, 'message': 'Face match successful.','face_data':submitted_features_new})
                        else:
                            return jsonify({'status': 'fail', 'message': 'Face not matched'})
                    # If no match found
                    cursor.close()
                    connection.close()
                    
                else:
                    return jsonify({'status': 'fail', 'message': 'Failed to connect to database.'})
            else:
                return jsonify({'status': 'fail', 'message': 'No face detected in the captured image.'})
        else:
            return jsonify({'status': 'fail', 'message': 'Image data not provided.'})
    except Exception as e:
        print("Error processing image for marking attendance:", e)
        return jsonify({'status': 'fail', 'message': 'An error occurred while processing the request.'})


             
if __name__ == '__main__':
    context = (os.environ.get('FLASK_SSL_CERT'),os.environ.get('FLASK_SSL_PRIVATE_KEY'))
    app.run(debug=os.environ.get('FLASK_DEBUG'), host=os.environ.get('FLASK_HOST'),port=os.environ.get('FLASK_PORT'),ssl_context=context)
    # app.run(debug=os.environ.get('FLASK_DEBUG'), host=os.environ.get('FLASK_HOST'),port=os.environ.get('FLASK_PORT'))
