import os
import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels
from utils.datautils.core50data import CORE50


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None


class iGanFake(object):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63/255)
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        class_order = args["class_order"]
        self.class_order = class_order

    def download_data(self):

        train_dataset = []
        test_dataset = []
        for id, name in enumerate(self.args["task_name"]):
            root_ = os.path.join(self.args["data_path"], name, 'train')
            sub_classes = os.listdir(root_) if self.args["multiclass"][id] else ['']
            for cls in sub_classes:
                for imgname in os.listdir(os.path.join(root_, cls, '0_real')):
                    train_dataset.append((os.path.join(root_, cls, '0_real', imgname), 0 + 2 * id))
                for imgname in os.listdir(os.path.join(root_, cls, '1_fake')):
                    train_dataset.append((os.path.join(root_, cls, '1_fake', imgname), 1 + 2 * id))

        for id, name in enumerate(self.args["task_name"]):
            root_ = os.path.join(self.args["data_path"], name, 'val')
            sub_classes = os.listdir(root_) if self.args["multiclass"][id] else ['']
            for cls in sub_classes:
                for imgname in os.listdir(os.path.join(root_, cls, '0_real')):
                    test_dataset.append((os.path.join(root_, cls, '0_real', imgname), 0 + 2 * id))
                for imgname in os.listdir(os.path.join(root_, cls, '1_fake')):
                    test_dataset.append((os.path.join(root_, cls, '1_fake', imgname), 1 + 2 * id))

        self.train_data, self.train_targets = split_images_labels(train_dataset)
        self.test_data, self.test_targets = split_images_labels(test_dataset)


class iCore50(iData):
    use_path = False
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]


    def __init__(self, args):
        self.args = args
        class_order = np.arange(8 * 50).tolist()
        self.class_order = class_order


    def download_data(self):
        datagen = CORE50(root=self.args["data_path"], scenario="ni")
        # print(self.args["data_path"])
        #<> print(datagen)

        dataset_list = []
        for i, train_batch in enumerate(datagen):
            # print(i) # 0-7
            imglist, labellist = train_batch
            # print(imglist.shape)  # 14991, 14995, ......
            # print(labellist.shape)
            labellist += i*50 ### note that the DIL is represented to CIL by S-prompt
            imglist = imglist.astype(np.uint8)
            dataset_list.append([imglist, labellist])
        train_x = np.concatenate(np.array(dataset_list, dtype=object)[:, 0])
        train_y = np.concatenate(np.array(dataset_list, dtype=object)[:, 1])
        # print(train_x.shape) # (119894, 128, 128, 3)
        # print(train_y.shape) # (119894,)
        self.train_data = train_x
        self.train_targets = train_y

        test_x, test_y = datagen.get_test_set()
        test_x = test_x.astype(np.uint8)
        self.test_data = test_x
        self.test_targets = test_y


class iDomainNet(iData):

    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]


    def __init__(self, args):
        self.args = args
        class_order = np.arange(6 * 345).tolist()
        self.class_order = class_order
        self.domain_names = ["real", "quickdraw", "painting", "sketch", "infograph", "clipart", ] # order 1
        # self.domain_names = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch", ] # order 2
        # self.domain_names = ["quickdraw", "infograph", "clipart", "painting", "sketch", "real", ] # order 3
        # self.domain_names = ["painting", "sketch", "clipart", "real", "infograph", "quickdraw", ] # order 4
        # self.domain_names = ["infograph", "clipart", "painting", "quickdraw", "real", "sketch", ] # order 5
        # self.domain_names = ["sketch", "clipart", "painting", "quickdraw", "real", "infograph", ] # order 6 
        
    def download_data(self):
        self.image_list_root = self.args["data_path"]

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "train" + ".txt") for d in self.domain_names]
        imgs = []
        for taskid, image_list_path in enumerate(image_list_paths):
            image_list = open(image_list_path).readlines()
            imgs += [(val.split()[0], int(val.split()[1]) + taskid * 345) for val in image_list]
        train_x, train_y = [], []
        for item in imgs:
            train_x.append(os.path.join(self.image_list_root, item[0]))
            train_y.append(item[1])
        self.train_data = np.array(train_x)
        self.train_targets = np.array(train_y)

        image_list_paths = [os.path.join(self.image_list_root, d + "_" + "test" + ".txt") for d in self.domain_names]
        imgs = []
        for taskid, image_list_path in enumerate(image_list_paths):
            image_list = open(image_list_path).readlines()
            imgs += [(val.split()[0], int(val.split()[1]) + taskid * 345) for val in image_list]
        train_x, train_y = [], []
        for item in imgs:
            train_x.append(os.path.join(self.image_list_root, item[0]))
            train_y.append(item[1])
        self.test_data = np.array(train_x)
        self.test_targets = np.array(train_y)

class iImageNet_R(iData):
    use_path = True

    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        # There are 15 domains, 200 classes in total
        self.num_classes_per_domain = 200
        self.domain_names = [
            'art', 'cartoon', 'deviantart', 'graffiti', 'embroidery',
            'graphic', 'origami', 'painting', 'misc', 'sticker',
            'sculpture', 'sketch', 'tattoo', 'toy', 'videogame'
        ]
        self.class_order = np.arange(len(self.domain_names) * self.num_classes_per_domain).tolist()

    def download_data(self):
        self.image_list_root = "./utils/image_list/imagenet-r_list"
        self.data_root = self.args["data_path"]

        # Load training data
        train_imgs = []
        for domain_id, domain in enumerate(self.domain_names):
            list_path = os.path.join(self.image_list_root, domain + "_train.txt")
            lines = open(list_path).readlines()
            domain_offset = domain_id * self.num_classes_per_domain
            train_imgs += [(os.path.join(self.data_root, val.split()[0]), int(val.split()[1]) + domain_offset)
                           for val in lines]

        train_x = [item[0] for item in train_imgs]
        train_y = [item[1] for item in train_imgs]
        self.train_data = np.array(train_x)
        self.train_targets = np.array(train_y)

        # Load test data
        test_imgs = []
        for domain_id, domain in enumerate(self.domain_names):
            list_path = os.path.join(self.image_list_root, domain + "_test.txt")
            lines = open(list_path).readlines()
            domain_offset = domain_id * self.num_classes_per_domain
            test_imgs += [(os.path.join(self.data_root, val.split()[0]), int(val.split()[1]) + domain_offset)
                          for val in lines]

        test_x = [item[0] for item in test_imgs]
        test_y = [item[1] for item in test_imgs]
        self.test_data = np.array(test_x)
        self.test_targets = np.array(test_y)
    
class iImageNet_C(iData):
    use_path = True

    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        # There are 15 domains, 200 classes in total
        self.num_classes_per_domain = 200
        self.domain_names = ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
                            'contrast', 'elastic_transform', 'jpeg_compression', 'pixelate',
                            'spatter', 'speckle_noise',
                            'gaussian_noise', 'shot_noise',
                            'fog', 'frost', 'snow']
        self.class_order = np.arange(len(self.domain_names) * self.num_classes_per_domain).tolist()

    def download_data(self):
        self.image_list_root = "./utils/image_list/imagenet-c_list"
        self.data_root = self.args["data_path"]

        # Load training data
        train_imgs = []
        for domain_id, domain in enumerate(self.domain_names):
            list_path = os.path.join(self.image_list_root, domain + "_train.txt")
            lines = open(list_path).readlines()
            domain_offset = domain_id * self.num_classes_per_domain
            train_imgs += [(os.path.join(self.data_root, val.split()[0]), int(val.split()[1]) + domain_offset)
                           for val in lines]

        train_x = [item[0] for item in train_imgs]
        train_y = [item[1] for item in train_imgs]
        self.train_data = np.array(train_x)
        self.train_targets = np.array(train_y)

        # Load test data
        test_imgs = []
        for domain_id, domain in enumerate(self.domain_names):
            list_path = os.path.join(self.image_list_root, domain + "_test.txt")
            lines = open(list_path).readlines()
            domain_offset = domain_id * self.num_classes_per_domain
            test_imgs += [(os.path.join(self.data_root, val.split()[0]), int(val.split()[1]) + domain_offset)
                          for val in lines]

        test_x = [item[0] for item in test_imgs]
        test_y = [item[1] for item in test_imgs]
        self.test_data = np.array(test_x)
        self.test_targets = np.array(test_y)

class iImageNet_CR(iData):
    use_path = True

    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        self.num_classes_per_domain = 200

        self.domain_names_c = [
            'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
            'contrast', 'elastic_transform', 'jpeg_compression', 'pixelate',
            'spatter', 'speckle_noise', 'gaussian_noise', 'shot_noise',
            'fog', 'frost', 'snow'
        ]
        self.domain_names_r = [
            'art', 'cartoon', 'deviantart', 'graffiti', 'embroidery',
            'graphic', 'origami', 'painting', 'misc', 'sticker',
            'sculpture', 'sketch', 'tattoo', 'toy', 'videogame'
        ]
        self.class_order = np.arange((len(self.domain_names_c) + len(self.domain_names_r)) * self.num_classes_per_domain).tolist()

    def download_data(self):
        self.image_list_root_c = "./utils/image_list/imagenet-c_list"
        self.image_list_root_r = "./utils/image_list/imagenet-r_list"
        self.data_root = self.args["data_path"]

        train_imgs = []
        test_imgs = []
        for domain_id in range(len(self.domain_names_c) + len(self.domain_names_r)):
            if domain_id % 2 == 0:
                # => ImageNet-C
                domain_index = domain_id // 2
                domain_name = self.domain_names_c[domain_index]
                image_list_root = self.image_list_root_c
                image_data_root = os.path.join(self.data_root, "imagenet-c")
            else:
                # => ImageNet-R
                domain_index = (domain_id - 1) // 2
                domain_name = self.domain_names_r[domain_index]
                image_list_root = self.image_list_root_r
                image_data_root = os.path.join(self.data_root, "imagenet-r")

            domain_offset = domain_id * self.num_classes_per_domain

            # train set
            train_path = os.path.join(image_list_root, domain_name + "_train.txt")
            train_lines = open(train_path).readlines()
            train_imgs += [(os.path.join(image_data_root, line.split()[0]), int(line.split()[1]) + domain_offset) for line in train_lines]

            # test set
            test_path = os.path.join(image_list_root, domain_name + "_test.txt")
            test_lines = open(test_path).readlines()
            test_imgs += [(os.path.join(image_data_root, line.split()[0]), int(line.split()[1]) + domain_offset) for line in test_lines]
        
        self.train_data = np.array([img[0] for img in train_imgs])
        self.train_targets = np.array([img[1] for img in train_imgs])
        self.test_data = np.array([img[0] for img in test_imgs])
        self.test_targets = np.array([img[1] for img in test_imgs])
