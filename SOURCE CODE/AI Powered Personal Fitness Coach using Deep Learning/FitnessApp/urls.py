from django.urls import path

from . import views

urlpatterns = [path("index.html", views.index, name="index"),
	             path('UserLogin.html', views.UserLogin, name="UserLogin"), 
	       path('UserLoginAction', views.UserLoginAction, name="UserLoginAction"),
	       path('TrainDetection', views.TrainDetection, name="TrainDetection"),
	       path('Predict', views.Predict, name="Predict"),
	       path('PredictAction', views.PredictAction, name="PredictAction"),
	       path('PredictVideo', views.PredictVideo, name="PredictVideo"),
	       path('PredictVideoAction', views.PredictVideoAction, name="PredictVideoAction"),
	       path('Graph', views.Graph, name="Graph"),	       
]
