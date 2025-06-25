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

face = 'Dataset/palm'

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

X_train = []
Y_train = []

for root, dirs, directory in os.walk(face):
    for j in range(len(directory)):
        name = os.path.basename(root)
        if 'Thumbs.db' not in directory[j]:
            img = cv2.imread(root+"/"+directory[j])
            img = cv2.resize(img, (64,64))
            #img = gaborProcess(img,gabor_filter)
            im2arr = np.array(img)
            im2arr = im2arr.reshape(64,64,3)
            X_train.append(im2arr)
            Y_train.append(int(name)-1)

X_train = np.asarray(X_train)
Y_train = np.asarray(Y_train)
print(Y_train)

X_train = X_train.astype('float32')
X_train = X_train/255
    

#indices = np.arange(X_train.shape[0])
#np.random.shuffle(indices)
#X_train = X_train[indices]
#Y_train = Y_train[indices]
#Y_train = to_categorical(Y_train)
print(Y_train)
np.save("features/palmX.txt",X_train)
np.save("features/palmY.txt",Y_train)

faceX = np.load("features/palmX.txt.npy")
faceY = np.load("features/palmY.txt.npy")


cv2.imshow("face",faceX[0])
cv2.waitKey(0)


print(faceX.shape)
print(Y_train.shape)









            
