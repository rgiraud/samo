import os
import glob
import numpy as np
from scipy.io import loadmat
from skimage.io import imread
import torchvision.transforms as transforms
from torch.utils.data import Dataset


class BSDS(Dataset):

    def __init__(self, path, split='test', preprocess=False, ext='jpg'):
        self.path = path
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be one of train, val, test')
        self.split = split
        images_path = os.path.join(self.path, f'images/{self.split}')
        print(images_path)
        self.images_list = sorted(glob.glob(os.path.join(images_path, '*.'+ext)))
        annotations_path = os.path.join(self.path, f'groundTruth/{self.split}')
        self.annotations_list = sorted(glob.glob(os.path.join(annotations_path, '*.mat')))
        self.preprocess = preprocess
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            # transforms.Resize(256),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __getitem__(self, index):
        image_fname = self.images_list[index]
        image = imread(image_fname)
        if self.preprocess:
            image = image / 255.
            image = self.transforms(image)
        #annotations_fname = self.annotations_list[index]
        #annotations = loadmat(annotations_fname)['groundTruth'][0]
        #annotations = np.array([annotations[i][0, 0][0] for i in range(len(annotations))])
        return image #, annotations

    def __len__(self):
        return len(self.images_list)
