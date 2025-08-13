import matplotlib
matplotlib.use('Agg')
from django.shortcuts import render
from datetime import datetime
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.core.files.storage import FileSystemStorage
import os
import base64
import pandas as pd #pandas to read and explore dataset
import numpy as np
import io
import pickle
import matplotlib.pyplot as plt
import cv2
from ultralytics import YOLO

global username
#yolo confidence threshold to detect skin disorder
CONFIDENCE_THRESHOLD = 0.50
GREEN = (0, 255, 0)

yolo_model = YOLO("model/best.pt")
print("Yolo Model Loaded")

def TrainDetection(request):
    if request.method == 'GET':
        cnn_train_detection = cv2.imread("model/result.png")
        plt.figure(figsize=(12,7))
        plt.imshow(cnn_train_detection)
        plt.title("CNN Activity Recognition Accuracy Graph")
        plt.axis('off')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()
        #plt.close()
        context= {'data':"CNN Activity Recognition Accuracy Graph", 'img': img_b64}
        return render(request, 'UserScreen.html', context)

def Graph(request):
    if request.method == 'GET':
        cnn_train_detection = cv2.imread("model/results.png")
        plt.figure(figsize=(12,7))
        plt.imshow(cnn_train_detection)
        plt.title("CNN Training Graph")
        plt.axis('off')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()
        #plt.close()
        context= {'data':"CNN Training Graph", 'img': img_b64}
        return render(request, 'UserScreen.html', context)    

def getPlan(label):
    output = ""
    with open("FitnessApp/static/Guidance/"+label+".txt", "r") as file:
        for line in file:
            output += line.strip()+"<br/>"
    file.close()
    if len(output) > 0:
        data = "<font size=4 color=blue>Exercise Plan Details & Recommendations</font><br/>"
        data += "<font size=4 color=blue>Activity Recognized As : "+label+"</font><br/>"
        data = data + output
    return data

def detectActivity(frame):
    global yolo_model
    plan = ""
    labels = ['Bent Knee Crunch', 'Biceps Brachii Stretch', 'Bicycle Crunch', 'Boat Pose', 'BoundAnglePose', 'Bridge', 'Camel Pose', 'Cat Cow Pose',
              'Child Pose', 'Claim Exercise', 'Clam Exercise', 'Cobra Pose', 'Cross Leg Forward Bend', 'Deltoid Muscle Stretch', 'Downward-Facing Dog Pose',
              'Frog Pose', 'Iliopsoas Muscle Stretch', 'InnerThighLift', 'LegRaise0', 'LegRaise10', 'LegRaise30', 'LegRaise60',
              'LegRaise90', 'Locust Pose', 'Lunge', 'Pigeon Pose', 'Plank', 'Raise Leg Crunch', 'Reverse Prayer Pose', 'Seated Side Bend',
              'SidePlank', 'Squat', 'Standing Forward Bend', 'Super Men Pose', 'Triceps Stretch', 'Upper Trapezius Stretch']
    detections = yolo_model(frame)[0]
    # loop over the detections
    for data in detections.boxes.data.tolist():
        print(data)
        # extract the confidence (i.e., probability) associated with the detection
        confidence = data[4]
        cls_id = data[5]
        # filter out weak detections by ensuring the 
        # confidence is greater than the minimum confidence
        if float(confidence) >= CONFIDENCE_THRESHOLD:
            xmin, ymin, xmax, ymax = int(data[0]), int(data[1]), int(data[2]), int(data[3])
            cv2.rectangle(frame, (xmin, ymin) , (xmax, ymax), GREEN, 2)
            cv2.putText(frame, labels[int(cls_id)], (xmin, ymin+60),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (255, 0, 0), 2)
            plan = getPlan(labels[int(cls_id)])
            break
    return frame, plan

def PredictAction(request):
    if request.method == 'POST':
        filename = request.FILES['t1'].name
        image = request.FILES['t1'].read() #reading uploaded file from user
        if os.path.exists("FitnessApp/static/"+filename):
            os.remove("FitnessApp/static/"+filename)
        with open("FitnessApp/static/"+filename, "wb") as file:
            file.write(image)
        file.close()
        img = cv2.imread("FitnessApp/static/"+filename)
        img, plan = detectActivity(img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (500,300))#display image with predicted output
        plt.imshow(img)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close()
        img_b64 = base64.b64encode(buf.getvalue()).decode() 
        context= {'data':plan, 'img': img_b64}
        return render(request, 'UserScreen.html', context)

def PredictVideoAction(request):
    if request.method == 'POST':
        filename = request.FILES['t1'].name
        image = request.FILES['t1'].read() #reading uploaded file from user
        if os.path.exists("FitnessApp/static/"+filename):
            os.remove("FitnessApp/static/"+filename)
        with open("FitnessApp/static/"+filename, "wb") as file:
            file.write(image)
        file.close()
        video_cap = cv2.VideoCapture("FitnessApp/static/"+filename)
        while True:
            ret, frame = video_cap.read()
            if ret == True:
                frame, plan = detectActivity(frame)
                cv2.imshow("Fitness Activity Output", frame)
                if cv2.waitKey(50) == ord("q"):
                    break
            else:
                break
        video_cap.release()
        cv2.destroyAllWindows()
        context= {'data':'Processing Completed'}
        return render(request, 'UserScreen.html', context)

def PredictVideo(request):
    if request.method == 'GET':
        return render(request,'PredictVideo.html', {}) 

def Predict(request):
    if request.method == 'GET':
        return render(request,'Predict.html', {})                 

def index(request):
    if request.method == 'GET':
        return render(request,'index.html', {})

def Register(request):
    if request.method == 'GET':
       return render(request, 'Register.html', {})
    
def UserLogin(request):
    if request.method == 'GET':
       return render(request, 'UserLogin.html', {})

def UserLoginAction(request):
    if request.method == 'POST':
        global username, contract, usersList
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        if username == 'admin' and password == 'admin':
            output = 'Welcome '+username
            context= {'data':output}
            return render(request, "UserScreen.html", context)
        else:
            context= {'data':'Invalid login details'}
            return render(request, 'UserLogin.html', context)
        


        


        
