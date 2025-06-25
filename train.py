import os
import cv2
import numpy as np
from keras.utils.np_utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential
from keras.models import model_from_json
import pickle

faceX = np.load("features/faceX.txt.npy")
print(faceX.shape)
faceY = np.load("features/faceY.txt.npy")

fingerX = np.load("features/fingerX.txt.npy")
print(fingerX.shape)
fingerY = np.load("features/fingerY.txt.npy")

irisX = np.load("features/irisX.txt.npy")
print(irisX.shape)
irisY = np.load("features/irisY.txt.npy")

earX = np.load("features/earX.txt.npy")
print(earX.shape)
earY = np.load("features/earY.txt.npy")

palmX = np.load("features/palmX.txt.npy")
print(palmX.shape)
palmY = np.load("features/palmY.txt.npy")


X = np.hstack((faceX, fingerX, irisX, earX, palmX))
Y = faceY
print(X.shape)
print(Y.shape)

indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
Y = Y[indices]
Y = to_categorical(Y)


classifier = Sequential()
classifier.add(Convolution2D(32, 3, 3, input_shape = (320, 64, 3), activation = 'relu'))
classifier.add(MaxPooling2D(pool_size = (2, 2)))
classifier.add(Convolution2D(32, 3, 3, activation = 'relu'))
classifier.add(MaxPooling2D(pool_size = (2, 2)))
classifier.add(Flatten())
classifier.add(Dense(output_dim = 256, activation = 'relu'))
classifier.add(Dense(output_dim = Y.shape[1], activation = 'softmax'))
print(classifier.summary())
classifier.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
hist =  classifier.fit(X, Y, batch_size=16, epochs=10, shuffle=True, verbose=2)
classifier.save_weights('model/multimodal_weights.h5')            
model_json = classifier.to_json()
with open("model/multimodal_model.json", "w") as json_file:
    json_file.write(model_json)
json_file.close()
f = open('model/multimodal_history.pckl', 'wb')
pickle.dump(hist.history, f)
f.close()


def gaborFilters():
    filters = []
    ksize = 31
    for theta in np.arange(0, np.pi, np.pi / 16):
        kern = cv2.getGaborKernel((ksize, ksize), 4.0, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F) #getting Gabor features
        kern /= 1.5*kern.sum()
        filters.append(kern)
    return filters

def gaborProcess(img, filters):
    accum = np.zeros_like(img)
    for kern in filters:
        fimg = cv2.filter2D(img, cv2.CV_8UC3, kern)
        np.maximum(accum, fimg, accum)
    return accum

gabor_filter = gaborFilters()


def getTestFingerImage(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64,64))
    img = gaborProcess(img,gabor_filter)
    return img

def getTestFaceImage(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64,64))
    return img

def getTestIrisImage(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64,64))
    return img

def getTestEarImage(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64,64))
    return img

def getTestPalmImage(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64,64))
    return img
    
with open('model/multimodal_model.json', "r") as json_file:
    loaded_model_json = json_file.read()
    multimodal = model_from_json(loaded_model_json)
json_file.close()
multimodal.load_weights("model/multimodal_weights.h5")
multimodal._make_predict_function()

finger = getTestFingerImage('testImages/sample3/finger.jpg')
face = getTestFaceImage('testImages/sample3/face.jpg')
iris = getTestIrisImage('testImages/sample3/iris.jpg')
ear = getTestEarImage('testImages/sample3/ear.jpg')
palm = getTestEarImage('testImages/sample3/palm.jpg')

fin = []
fin.append(finger)
fa = []
fa.append(face)
fa = np.asarray(fa)
fin = np.asarray(fin)
ir = []
ir.append(iris)
ir = np.asarray(ir)

ea = []
ea.append(ear)
ea = np.asarray(ea)

pa = []
pa.append(palm)
pa = np.asarray(pa)

test = np.hstack((fa, fin, ir, ea, pa))
test = test.astype('float32')
test = test/255
print(test.shape)
predict = multimodal.predict(test)
predict = np.argmax(predict) + 1
print(predict)











            
