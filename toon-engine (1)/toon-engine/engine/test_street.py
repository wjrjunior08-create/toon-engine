import cv2
from core import *
from char import draw_char
from cast import look
fr = Frame(); cam = Cam((0.5, 1.5, 0.0), target=(0, 1.6, 30.0), f=1000)
env_street(fr, cam, time="dusk")
q = SceneQueue(fr, cam); q.char((-0.8, 0, 6.0), **look("kairo", arms=((0.6, 1.0), (0.3, 0.9)))); q.char((1.0, 0, 5.2), **look("ren", flip=True)); q.flush()
img = grade(bloom(fr.img, 200, 20, 0.4), sat=1.12); cv2.imwrite("street.jpg", vignette(img, 0.4), [cv2.IMWRITE_JPEG_QUALITY, 90])
