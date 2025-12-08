import imageio.v3 as iio
import glob

frames = sorted(glob.glob("FourDigits/frames/frame_*.png"))

images = []
for f in frames[::10]:
    images.append(iio.imread(f))

iio.imwrite(
    "FourDigits/training.gif",
    images,
    format='GIF',
    plugin='pillow',
    duration=[0.0001]*len(images),
    loop=0,
)